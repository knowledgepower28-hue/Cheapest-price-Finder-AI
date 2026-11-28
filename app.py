import os
import json
import re
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "").strip()


class CompareRequest(BaseModel):
    query: str
    location: str = "India"
    include_quick_commerce: bool = False


def parse_price(price_str: str) -> float:
    if not price_str:
        return float("inf")
    cleaned = re.sub(r"[^\d.]", "", str(price_str))
    try:
        return float(cleaned) if cleaned else float("inf")
    except ValueError:
        return float("inf")


def quick_ai_summary(query: str, location: str, top_deals: list) -> str:
    if not GEMINI_API_KEY or not top_deals:
        return ""
    prompt = (
        f"User searched '{query}' in {location}. Top prices: {', '.join(top_deals)}. "
        "Write 2 short sentences naming the cheapest platform and price."
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 120},
    }
    for model in ("gemini-3.5-flash-lite", "gemini-3.6-flash"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        try:
            r = requests.post(url, json=payload, timeout=5)
            if r.status_code == 200:
                txt = (
                    r.json()
                    .get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                if txt:
                    return txt.strip()
        except Exception:
            continue
    return ""


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/compare")
def compare_prices(req: CompareRequest):
    clean_query = req.query.strip()
    if not SERPAPI_KEY:
        return JSONResponse(
            status_code=500,
            content={"detail": "SERPAPI_KEY is missing in Render Environment Variables."},
        )

    # 1. Single fast Google Shopping India call via SerpApi
    serp_params = {
        "engine": "google_shopping",
        "q": clean_query,
        "location": req.location or "India",
        "gl": "in",
        "hl": "en",
        "api_key": SERPAPI_KEY,
    }

    try:
        resp = requests.get("https://serpapi.com/search.json", params=serp_params, timeout=10)
        data = resp.json()
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"detail": f"SerpApi connection error: {str(e)}"},
        )

    if "error" in data:
        return JSONResponse(
            status_code=400,
            content={"detail": f"SerpApi error: {data['error']}"},
        )

    results = []
    for item in data.get("shopping_results", [])[:15]:
        price_str = item.get("price", "")
        results.append({
            "title": item.get("title", clean_query),
            "source": item.get("source", "Online Store"),
            "platform": item.get("source", "Online Store"),
            "price": price_str or "Check Store",
            "numeric_price": parse_price(price_str),
            "link": item.get("link") or item.get("product_link") or "#",
            "thumbnail": item.get("thumbnail", ""),
            "delivery": item.get("delivery", "Standard Delivery"),
            "is_quick_commerce": False,
        })

    # Optional lightweight quick-commerce lookup only when checked
    if req.include_quick_commerce:
        try:
            qc_params = {
                "engine": "google",
                "q": f"{clean_query} price blinkit zepto instamart",
                "gl": "in",
                "hl": "en",
                "num": 4,
                "api_key": SERPAPI_KEY,
            }
            qc_resp = requests.get("https://serpapi.com/search.json", params=qc_params, timeout=6)
            if qc_resp.ok:
                for item in qc_resp.json().get("organic_results", [])[:3]:
                    link = item.get("link", "")
                    title = item.get("title", clean_query)
                    source = "Quick Commerce"
                    for store in ("Blinkit", "Zepto", "Instamart", "Swiggy", "BigBasket"):
                        if store.lower() in link.lower() or store.lower() in title.lower():
                            source = store
                            break
                    match = re.search(r"(?:₹|Rs\.?)\s?[\d,]+(?:\.\d+)?", item.get("snippet", ""))
                    price_str = match.group(0) if match else "Check App"
                    results.append({
                        "title": title,
                        "source": source,
                        "platform": source,
                        "price": price_str,
                        "numeric_price": parse_price(price_str),
                        "link": link,
                        "thumbnail": "",
                        "delivery": "10–30 mins",
                        "is_quick_commerce": True,
                    })
        except Exception:
            pass

    results.sort(key=lambda x: x["numeric_price"])

    if not results:
        summary = f"No exact matches found for '{clean_query}'. Try simpler keywords."
    else:
        best = results[0]
        top_deals = [f"{r['source']}: {r['price']}" for r in results[:4]]
        summary = quick_ai_summary(clean_query, req.location, top_deals) or (
            f"Cheapest option is {best['price']} on {best['source']} for {best['title']}."
        )

    return {
        "query": clean_query,
        "clean_query": clean_query,
        "search_query": clean_query,
        "summary": summary,
        "ai_summary": summary,
        "results": results,
        "deals": results,
    }
