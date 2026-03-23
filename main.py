import logging
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
import subprocess
import engine
import Weather

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# FastAPI Setup
app = FastAPI(title="Flexible Fashion Stylist API")

# Allow local frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class StyleRequest(BaseModel):
    prompt: str
    city: str | None = None  # Optional: If weather is needed and IP fails

@app.on_event("startup")
async def startup_event():
    """Initialize the AI Engine and Vector Embeddings gracefully on startup."""
    logger.info("Initializing AI Engine...")
    engine.get_searcher() 
    engine.get_llm()
    logger.info("Fashion Stylist Backend Ready.")

@app.get("/")
def read_root():
    return {"status": "online", "message": "Flexible Fashion Stylist is running."}

@app.post("/style")
def style_outfit(req: StyleRequest):
    searcher = engine.get_searcher()
    llm = engine.get_llm()
    
    logger.info(f"Received prompt: '{req.prompt}'")
    
    # PASS 1: Intention Extraction
    try:
        intent = llm.parse_intent(req.prompt)
        logger.info(f"Intent parsed: {intent}")
    except Exception as e:
        logger.error(f"Intent Parsing failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to parse intent using Ollama.")
        
    # Check for Ollama fallback error wrapping
    if "error" in intent:
         raise HTTPException(status_code=500, detail=f"Ollama failed to return valid JSON: {intent.get('raw')}")
         
    keywords = intent.get("keywords", [])
    if isinstance(keywords, list):
        vector_search_query = " ".join(keywords)
    else:
        vector_search_query = str(keywords)
    
    if not vector_search_query.strip():
        vector_search_query = req.prompt
        
    # Algorithmic Domain Classification Guardrails
    user_prompt_lower = req.prompt.lower()
    ethnic_kws = ["pooja", "puja", "diwali", "wedding", "festival", "traditional", "ceremony", "ethnic", "sangeet", "haldi", "eid"]
    formal_kws = ["office", "meeting", "business", "interview", "formal", "corporate", "work", "presentation", "conference"]
    sports_kws = ["gym", "workout", "running", "sports", "athletic", "training", "exercise", "jogging", "trek", "hike"]
    
    required_usage = "any"
    if any(w in user_prompt_lower for w in ethnic_kws):
        required_usage = "ethnic"
    elif any(w in user_prompt_lower for w in formal_kws):
        required_usage = "formal"
    elif any(w in user_prompt_lower for w in sports_kws):
        required_usage = "sports"
    else:
        # Fall back to LLM's best guess if our rigid dictionary doesn't catch it
        required_usage = str(intent.get("required_usage", "any")).lower()
        
    needs_weather = intent.get("needs_weather", False)
    
    # Auto-flag weather if prompt suggests outdoors, bypassing LLM limitations
    prompt_lower = req.prompt.lower()
    if any(word in prompt_lower for word in ["picnic", "outdoor", "park", "beach", "outside", "hike"]):
        needs_weather = True
        logger.info("Auto-flagged needs_weather=True due to outdoor keywords in prompt.")
    
    # -------------------------------------------------------------
    # Weather Integration
    # -------------------------------------------------------------
    weather_context = None
    if needs_weather:
        logger.info("Weather requested by LLM intent. Fetching weather...")
        lat, lon = None, None
        
        # Try manual city first
        if req.city:
            loc_data = Weather.city_to_coords(req.city)
            if loc_data:
                lat, lon, _, _ = loc_data
        
        # Fallback to IP 
        if not lat or not lon:
             loc_data = Weather.detect_location_ip()
             if loc_data:
                 lat, lon, _, _ = loc_data
                 
        if lat and lon:
            try:
                raw_weather = Weather.get_rich_weather_context(lat, lon)
                current = raw_weather.get("current", {})
                daily = raw_weather.get("daily", {})
                weather_context = {
                    "temp_c": current.get("temperature_2m"),
                    "feels_like_c": current.get("apparent_temperature"),
                    "condition_code": current.get("weather_code"),
                    "is_day": bool(current.get("is_day")),
                    "high_c": daily.get("temperature_2m_max", [None])[0],
                    "low_c": daily.get("temperature_2m_min", [None])[0],
                }
                logger.info(f"Grabbed weather context: {weather_context}")
            except Exception as e:
                logger.error(f"Weather fetching failed: {e}")

    # -------------------------------------------------------------
    # PASS 2: Semantic Vector Retrieval & Hard Constraints
    # -------------------------------------------------------------
    logger.info(f"Searching closet for query: '{vector_search_query}' with hard usage constraint: {required_usage}")
    # Fetch top 60 conceptually similar items.
    candidates_raw = searcher.search_items(vector_search_query, top_k=60)
    
    if not candidates_raw:
        raise HTTPException(status_code=404, detail="No items found in closet vector space.")

    if required_usage in ["formal", "casual", "ethnic", "sports"]:
        filtered_candidates = [item for item in candidates_raw if str(item.get("usage", "")).lower() == required_usage]
        if len(filtered_candidates) >= 6:
            candidates_raw = filtered_candidates
            logger.info(f"Applying strict {required_usage} constraint. {len(candidates_raw)} items remain.")
        else:
            logger.warning(f"Strict filtering for {required_usage} left too few items. Relaxing constraint and relying purely on semantic match.")

    # Filter to ensure the LLM gets a balanced choice (max 5 tops, 5 bottoms, 3 accessories)
    top_garments = {"shirt", "tshirt", "polo", "hoodie", "sweater", "jacket", "coat", "blazer", "kurta", "sherwani", "tank_top", "henley", "flannel_shirt", "sweatshirt", "trench_coat", "puffer_jacket", "waistcoat", "dress_shirt", "nehru_jacket", "denim_jacket", "top", "blouse", "tunic"}
    bottom_garments = {"trousers", "jeans", "chinos", "cargo_pants", "shorts", "sweatpants", "joggers", "dhoti", "track_pants", "skirt", "salwar", "leggings"}
    
    tops = []
    bottoms = []
    accs = []
    
    for item in candidates_raw:
        g = str(item.get("garment_type", "")).lower()
        if g in top_garments and len(tops) < 8:
            tops.append(item)
        elif g in bottom_garments and len(bottoms) < 8:
            bottoms.append(item)
        elif g not in top_garments and g not in bottom_garments and len(accs) < 5:
            accs.append(item)
            
    candidates = tops + bottoms + accs

    # -------------------------------------------------------------
    # PASS 3: Contextual Stylist
    # -------------------------------------------------------------
    logger.info("Passing top 10 candidates to LLM for final combination and reasoning...")
    try:
        final_style = llm.style_outfit(req.prompt, candidates, weather_context)
    except Exception as e:
         logger.error(f"Styling logic failed: {e}")
         raise HTTPException(status_code=500, detail="Ollama failed to style the outfit.")
         
    if "error" in final_style:
         raise HTTPException(status_code=500, detail=f"Ollama failed to return valid styling JSON: {final_style.get('raw')}")
    
    outfits = []
    generated_outfits = final_style.get("outfits", [])
    
    # Create a fast lookup dict
    item_dict = {item["id"]: item for item in candidates}
    
    for gen in generated_outfits:
        selected_ids = []
        if gen.get("combination_ids"):
            selected_ids.extend(gen.get("combination_ids"))
        else:
            if gen.get("top_id"): selected_ids.append(gen.get("top_id"))
            if gen.get("bottom_id"): selected_ids.append(gen.get("bottom_id"))
            if gen.get("accessory_id"): selected_ids.append(gen.get("accessory_id"))
        
        # Grab the actual item objects
        selected_items = [item_dict[oid] for oid in selected_ids if oid in item_dict]
        
        if selected_items:
            # Algorithmic reasoning formatting
            desc_parts = []
            for item in selected_items:
                desc = f"{item.get('color', '')} {item.get('garment_type', '')}".replace("_", " ").strip()
                desc_parts.append(desc)
            
            if len(desc_parts) > 1:
                item_str = ", ".join(desc_parts[:-1]) + " and " + desc_parts[-1]
            else:
                item_str = desc_parts[0] if desc_parts else "items"
                
            default_reason = f"A perfectly coordinated ensemble featuring a {item_str}. This selection matches the requested aesthetic and leverages compatible textures and silhouettes."
            
            outfits.append({
                "combination_ids": selected_ids,
                "combination_items": selected_items,
                "reasoning": gen.get("reasoning", default_reason)
            })
            
    # Default fallback array if the LLM output was malformed but it still provided IDs
    if not outfits and "combination_ids" in final_style:
        selected_ids = final_style.get("combination_ids", [])
        selected_items = [item_dict[oid] for oid in selected_ids if oid in item_dict]
        outfits = [{
            "combination_ids": selected_ids,
            "combination_items": selected_items,
            "reasoning": final_style.get("reasoning", "")
        }]
    
    return {
        "status": "success",
        "intent_parsed": intent,
        "weather_used": weather_context,
        "global_reasoning": final_style.get("global_reasoning", "No global reasoning provided."),
        "outfits": outfits
    }

@app.post("/upload_garments")
async def upload_clothes(file: UploadFile = File(...)):
    """
    Unified ATTYR Pipeline: Direct upload for Computer Vision processing.
    Uploads a photo -> Detects/Segments Garments -> Classifies them -> Adds to closet.json -> Re-indexes Vectors
    """
    target_dir = "temp_uploads"
    os.makedirs(target_dir, exist_ok=True)
    
    file_path = os.path.join(target_dir, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # Run our master ingestion script headlessly
        result = subprocess.run(
            ["python", "ingest_images.py", target_dir],
            capture_output=True,
            text=True,
            check=True
        )
        return {
            "status": "success",
            "message": f"Successfully ingested {file.filename} through DINO/SAM pipeline and re-indexed recommendations.",
            "pipeline_logs": result.stdout
        }
    except subprocess.CalledProcessError as e:
        return {
            "status": "error",
            "message": "Computer Vision pipeline crashed during classification.",
            "error_logs": e.stderr
        }
    finally:
        shutil.rmtree(target_dir, ignore_errors=True)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
