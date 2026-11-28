import os
import json
import re
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "").strip()

client = genai.Client(api_key=GEMINI_API_KEY)

# Fallback chain prevents 503 high-demand spikes from breaking searches
GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
]


class CompareRequest(BaseModel):
    query: str
    location: str = "India"
    include_quick_commerce: bool = True


def generate_with_fallback(prompt: str, json_mode: bool = False) -> str:
    last_error = None
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if json_mode else "text/plain",
        temperature=0.2,
    )
    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if response and response.text:
                return response.text.strip()
        except Exception as e:
            last_error = e
            print(f"[Fallback] {model_name} failed: {e}")
            continue
    raise RuntimeError(f"All Gemini models failed: {last_error}")


def parse_price(price_str: str) -> float:
    if not price_str:
        return float("inf")
    cleaned = re.sub(r"[^\d.]", "", str(price_str))
    try:
        return float(cleaned) if cleaned else float("inf")
    except ValueError:
        return float("inf")


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.post("/api/compare")
def compare_prices(req: CompareRequest):
    if not GEMINI_API_KEY or not SERPAPI_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GEMINI_API_KEY or SERPAPI_KEY in Render Environment Variables.",
        )

    # Step 1: Extract clean product search query via Gemini (with fallback)
    clean_query = req.query.strip()
    try:
        intent_prompt = (
            f"Extract the exact, clean Indian e-commerce product search query from: '{req.query}'. "
            'Return ONLY valid JSON: {"search_query": "..."}'
        )
        raw_intent = generate_with_fallback(intent_prompt, json_mode=True)
        parsed_intent = json.loads(raw_intent)
        if parsed_intent.get("search_query"):
            clean_query = parsed_intent["search_query"]
    except Exception as e:
        print(f"[Intent Warning] Using raw query due to error: {e}")

    # Step 2: Fetch live Google Shopping India prices via SerpApi
    serp_params = {
        "engine": "google_shopping",
        "q": clean_query,
        "location": req.location or "India",
        "gl": "in",
        "hl": "en",
        "api_key": SERPAPI_KEY,
    }

    try:
        serp_resp = requests.get("https://serpapi.com/search.json", params=serp_params, timeout=15)
        serp_resp.raise_for_status()
        serp_data = serp_resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"SerpApi request failed: {str(e)}")

    shopping_results = serp_data.get("shopping_results", [])

    # Optional Quick-Commerce search (Blinkit, Zepto, Swiggy Instamart, BigBasket)
    qc_results = []
    if req.include_quick_commerce:
        try:
            qc_params = {
                "engine": "google",
                "q": f"{clean_query} price blinkit OR zepto OR instamart OR bigbasket",
                "gl": "in",
                "hl": "en",
                "num": 6,
                "api_key": SERPAPI_KEY,
            }
            qc_resp = requests.get("https://serpapi.com/search.json", params=qc_params, timeout=12)
            if qc_resp.ok:
                for item in qc_resp.json().get("organic_results", [])[:4]:
                    link = item.get("link", "")
                    source = "Quick Commerce"
                    for store in ["Blinkit", "Zepto", "Instamart", "Swiggy", "BigBasket"]:
                        if store.lower() in link.lower() or store.lower() in item.get("title", "").lower():
                            source = store
                            break
                    snippet = item.get("snippet", "")
                    price_match = re.search(r"(?:₹|Rs\.?)\s?[\d,]+(?:\.\d+)?", snippet)
                    extracted_price = price_match.group(0) if price_match else "Check App"
                    qc_results.append({
                        "title": item.get("title", clean_query),
                        "source": source,
                        "price": extracted_price,
                        "numeric_price": parse_price(extracted_price),
                        "link": link,
                        "thumbnail": "",
                        "delivery": "10–30 mins (Quick Commerce)",
                    })
        except Exception as e:
            print(f"[Quick-Commerce Warning] Skipped due to timeout/error: {e}")

    # Normalize and sort all results lowest price first
    formatted_results = []
    for item in shopping_results[:15]:
        price_str = item.get("price", "")
        formatted_results.append({
            "title": item.get("title", clean_query),
            "source": item.get("source", "Online Store"),
            "price": price_str or "Check Store",
            "numeric_price": parse_price(price_str),
            "link": item.get("link") or item.get("product_link") or "#",
            "thumbnail": item.get("thumbnail", ""),
            "delivery": item.get("delivery", "Standard Delivery"),
        })

    all_results = formatted_results + qc_results
    all_results.sort(key=lambda x: x["numeric_price"])

    # Step 3: Generate short AI buying recommendation (with graceful fallback)
    if not all_results:
        summary = f"No live listings found for '{clean_query}'. Try simplifying the product name or weight."
    else:
        top_deals = [
            f"{r['source']}: {r['price']} ({r['title']})"
            for r in all_results[:5]
        ]
        try:
            summary_prompt = (
                f"You are a concise Indian shopping assistant. User searched '{req.query}' in {req.location}. "
                f"Top offers found: {json.dumps(top_deals)}. "
                "In 2 short sentences, state which platform has the cheapest deal and mention any quick-commerce option if available."
            )
            summary = generate_with_fallback(summary_prompt, json_mode=False)
        except Exception:
            best = all_results[0]
            summary = f"Cheapest option found is {best['price']} on {best['source']} for {best['title']}."

    return {
        "query": clean_query,
        "summary": summary,
        "results": all_results,
    }
