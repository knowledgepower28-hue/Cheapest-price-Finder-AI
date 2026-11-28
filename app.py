import os
import json
import re
import concurrent.futures
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]


class CompareRequest(BaseModel):
    query: str
    location: str = "India"
    include_quick_commerce: bool = True


def call_gemini_rest(prompt: str, json_mode: bool = False) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY")

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 300,
        },
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    last_err = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        try:
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                if text:
                    return text.strip()
            last_err = f"{model} HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            last_err = f"{model} exception: {e}"
    raise RuntimeError(last_err or "All Gemini models failed")


def parse_price(price_str: str) -> float:
    if not price_str:
        return float("inf")
    cleaned = re.sub(r"[^\d.]", "", str(price_str))
    try:
        return float(cleaned) if cleaned else float("inf")
    except ValueError:
        return float("inf")


def fetch_google_shopping(query: str, location: str) -> list:
    params = {
        "engine": "google_shopping",
        "q": query,
        "location": location or "India",
        "gl": "in",
        "hl": "en",
        "api_key": SERPAPI_KEY,
    }
    resp = requests.get("https://serpapi.com/search.json", params=params, timeout=12)
    resp.raise_for_status()
    items = resp.json().get("shopping_results", [])
    results = []
    for item in items[:15]:
        price_str = item.get("price", "")
        results.append({
            "title": item.get("title", query),
            "source": item.get("source", "Online Store"),
            "platform": item.get("source", "Online Store"),
            "price": price_str or "Check Store",
            "numeric_price": parse_price(price_str),
            "link": item.get("link") or item.get("product_link") or "#",
            "thumbnail": item.get("thumbnail", ""),
            "delivery": item.get("delivery", "Standard Delivery"),
            "is_quick_commerce": False,
        })
    return results


def fetch_quick_commerce(query: str) -> list:
    params = {
        "engine": "google",
        "q": f"{query} price blinkit OR zepto OR instamart OR bigbasket",
        "gl": "in",
        "hl": "en",
        "num": 5,
        "api_key": SERPAPI_KEY,
    }
    try:
        resp = requests.get("https://serpapi.com/search.json", params=params, timeout=8)
        if not resp.ok:
            return []
        results = []
        for item in resp.json().get("organic_results", [])[:4]:
            link = item.get("link", "")
            title = item.get("title", query)
            source = "Quick Commerce"
            for store in ["Blinkit", "Zepto", "Instamart", "Swiggy", "BigBasket"]:
                if store.lower() in link.lower() or store.lower() in title.lower():
                    source = store
                    break
            snippet = item.get("snippet", "")
            match = re.search(r"(?:₹|Rs\.?)\s?[\d,]+(?:\.\d+)?", snippet)
            price_str = match.group(0) if match else "Check App"
            results.append({
                "title": title,
                "source": source,
                "platform": source,
                "price": price_str,
                "numeric_price": parse_price(price_str),
                "link": link,
                "thumbnail": "",
                "delivery": "10–30 mins (Quick Commerce)",
                "is_quick_commerce": True,
            })
        return results
    except Exception:
        return []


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

    raw_query = req.query.strip()
    clean_query = raw_query

    # Step 1: Fast query cleanup (falls back to raw query immediately if slow)
    try:
        intent_prompt = (
            f"Extract the clean Indian product search query from: '{raw_query}'. "
            'Return ONLY JSON: {"search_query": "..."}'
        )
        parsed = json.loads(call_gemini_rest(intent_prompt, json_mode=True))
        if parsed.get("search_query"):
            clean_query = parsed["search_query"].strip()
    except Exception as e:
        print(f"[Intent skipped] {e}")

    # Step 2: Fetch Shopping + Quick-Commerce concurrently so Render stays fast
    shopping_results = []
    qc_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_shop = pool.submit(fetch_google_shopping, clean_query, req.location)
        f_qc = pool.submit(fetch_quick_commerce, clean_query) if req.include_quick_commerce else None
        try:
            shopping_results = f_shop.result(timeout=14)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"SerpApi error: {e}")
        if f_qc:
            try:
                qc_results = f_qc.result(timeout=10)
            except Exception:
                qc_results = []

    all_results = shopping_results + qc_results
    all_results.sort(key=lambda x: x["numeric_price"])

    # Step 3: Short buying recommendation
    if not all_results:
        summary = f"No exact matches found for '{clean_query}'. Try simpler keywords."
    else:
        best = all_results[0]
        top_deals = [f"{r['source']}: {r['price']}" for r in all_results[:4]]
        try:
            summary_prompt = (
                f"User searched '{clean_query}' in {req.location}. Top prices: {', '.join(top_deals)}. "
                "Write 2 crisp sentences naming the cheapest platform and price."
            )
            summary = call_gemini_rest(summary_prompt, json_mode=False)
        except Exception:
            summary = f"Cheapest option is {best['price']} on {best['source']} for {best['title']}."

    return {
        "query": clean_query,
        "clean_query": clean_query,
        "search_query": clean_query,
        "summary": summary,
        "ai_summary": summary,
        "results": all_results,
        "deals": all_results,
    }
