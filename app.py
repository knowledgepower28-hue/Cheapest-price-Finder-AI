import os
import json
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

# Initialize FastAPI app
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set your API keys here (or via environment variables)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "YOUR_SERPAPI_KEY_HERE")

client = genai.Client(api_key=GEMINI_API_KEY)

class SearchRequest(BaseModel):
    query: str
    location: str = "Ghaziabad, Uttar Pradesh, India"

@app.get("/")
def serve_home():
    return FileResponse("index.html")

@app.post("/api/compare")
def compare_prices(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Product query is required.")

    # 1. Use Gemini to normalize the user's natural language query
    clean_prompt = f"""
    Extract the exact clean product search query (including brand, product name, and exact weight/size/variant if mentioned) 
    from this user input: "{req.query}".
    Return ONLY the clean search string, nothing else.
    Example: "cheapest ashirwad ata 5 kilo" -> "Aashirvaad Shudh Chakki Atta 5kg"
    """
    norm_response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=clean_prompt,
    )
    clean_query = norm_response.text.strip()

    # 2. Fetch live Indian e-commerce prices via SerpApi (Google Shopping India)
    params = {
        "engine": "google_shopping",
        "q": clean_query,
        "location": req.location,
        "gl": "in",
        "hl": "en",
        "api_key": SERPAPI_KEY
    }
    
    serp_res = requests.get("https://serpapi.com/search.json", params=params).json()
    raw_results = serp_res.get("shopping_results", [])

    if not raw_results:
        return {
            "clean_query": clean_query,
            "best_deal": None,
            "offers": [],
            "message": "No live listings found. Try a slightly broader product name."
        }

    # Prepare top 15 results for Gemini to verify and rank
    candidates = []
    for item in raw_results[:15]:
        candidates.append({
            "title": item.get("title"),
            "store": item.get("source"),
            "price_text": item.get("price"),
            "numeric_price": item.get("extracted_price"),
            "delivery": item.get("delivery", "Check site for delivery"),
            "link": item.get("product_link") or item.get("link"),
            "thumbnail": item.get("thumbnail")
        })

    # 3. Use Gemini to filter out wrong variants (e.g. 1kg vs 5kg) and sort by true lowest price
    filter_prompt = f"""
    The user is looking for: "{clean_query}".
    Below is a JSON list of product listings from Indian e-commerce stores:
    {json.dumps(candidates)}

    Task:
    1. Keep ONLY items that match the exact product and weight/size/variant requested by the user (exclude accessories, empty boxes, or different pack sizes).
    2. Deduplicate if the exact same store appears twice at the same price.
    3. Sort the valid matches from LOWEST numeric_price to HIGHEST.
    4. Return a strict JSON object with two keys:
       - "summary": A short 1-sentence recommendation naming the cheapest platform and price in ₹.
       - "offers": The sorted array of matching offer objects (keep all original fields: title, store, price_text, numeric_price, delivery, link, thumbnail).
    """

    ai_eval = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=filter_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    try:
        parsed = json.loads(ai_eval.text)
    except Exception:
        parsed = {"summary": f"Showing top results for {clean_query}", "offers": candidates}

    return {
        "clean_query": clean_query,
        "summary": parsed.get("summary", ""),
        "offers": parsed.get("offers", [])
    }
