import json
import logging
import sqlite3
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

class OllamaClient:
    def __init__(self, model="llama3.2", base_url="http://localhost:11434"):
        self.model = model
        self.api_url = f"{base_url}/api/generate"
        
    def _generate(self, prompt, system_prompt="", format="json"):
        """Helper to call Ollama's generate API and strictly request JSON if needed."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "num_gpu": 0  # Force CPU inference to bypass GTX 1650 CUDA buffer crashes
            }
        }
        
        if format == "json":
            payload["format"] = "json"
            
        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            result = response.json().get("response", "")
            if format == "json":
                return json.loads(result)
            return result
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API error: {e}")
            raise RuntimeError(f"Failed to communicate with local Ollama instance. Is it running? {e}")
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Ollama JSON response: {e}\nRaw output: {result}")
            # Fallback if standard parsing fails due to bad formatting from 1b model
            return {"error": "LLM failed to return valid JSON format.", "raw": result}

    def parse_intent(self, user_prompt):
        """Pass 1: Extracts a Visual Search Query and weather flag from the user's styling prompt."""
        system = (
            "You are a fashion search engine API.\n"
            "Convert the user's styling request into a list of specific clothing and aesthetic keywords.\n"
            "CRITICAL OCCAISON RULES:\n"
            "- Traditional Indian events ('Pooja', 'Diwali', 'Wedding') MUST be classified as 'ethnic'.\n"
            "- Office/Business meetings MUST be classified as 'formal'.\n"
            "Return ONLY a JSON object exactly matching this schema:\n"
            '{"keywords": ["yellow", "kurta", "ceremony"], "required_usage": "formal" | "casual" | "ethnic" | "sports" | "any", "needs_weather": true}'
        )
        
        prompt = f"Analyze this user prompt and generate the search query: '{user_prompt}'"
        return self._generate(prompt, system_prompt=system)

    def style_outfit(self, user_prompt, candidates, weather_data=None):
        """Pass 3: The Contextual Stylist"""
        top_garments = {"shirt", "tshirt", "polo", "hoodie", "sweater", "jacket", "coat", "blazer", "kurta", "sherwani", "tank_top", "henley", "flannel_shirt", "sweatshirt", "trench_coat", "puffer_jacket", "waistcoat", "dress_shirt", "nehru_jacket", "denim_jacket", "top", "blouse", "tunic"}
        bottom_garments = {"trousers", "jeans", "chinos", "cargo_pants", "shorts", "sweatpants", "joggers", "dhoti", "track_pants", "skirt", "salwar", "leggings"}
        
        tops_text = "Tops Available:\n"
        bottoms_text = "Bottoms Available:\n"
        accs_text = "Accessories Available:\n"
        
        for item in candidates:
            desc = f"{item.get('color', '')} {item.get('fit', '')} {item.get('garment_type', '')} made of {item.get('material', '')} for {item.get('usage', '')}"
            line = f"- ID: {item.get('id')} | {desc.strip()}\n"
            
            g_type = str(item.get('garment_type', '')).lower()
            if g_type in top_garments:
                tops_text += line
            elif g_type in bottom_garments:
                bottoms_text += line
            else:
                accs_text += line
                
        candidates_text = f"{tops_text}\n{bottoms_text}\n{accs_text}"
            
        weather_context = f"Current Weather context: {weather_data}" if weather_data else "No specific weather context provided."
        
        system = (
            "You are an expert AI Fashion Stylist responding as a strict JSON API.\n"
            "Your task is to select 3 DISTINCT outfits from the provided Available Items.\n"
            "CRITICAL RULES:\n"
            "1. You MUST ALWAYS pick exactly 1 'Top', 1 'Bottom', and optionally 1 'Accessory' for each outfit.\n"
            "2. DO NOT hallucinate IDs. Only use IDs exactly as printed in the Available Items lists.\n"
            "3. Ensure the 3 outfits are distinct from each other.\n"
            "You must return ONLY a JSON object exactly matching this schema:\n"
            '{"outfits": [{"top_id": "ID", "bottom_id": "ID", "accessory_id": "ID"}]}'
        )
        
        prompt = (
            f"User Prompt: '{user_prompt}'\n"
            f"{weather_context}\n"
            f"{candidates_text}\n\n"
            "Build 3 unique outfits. Provide strict JSON."
        )
        
        return self._generate(prompt, system_prompt=system)


class SemanticMatcher:
    def __init__(self, closet_path="closet.json", vectors_path="closet_vectors.npy"):
        logger.info("Initializing Marqo-FashionCLIP Semantic Matcher...")
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            self.model = CLIPModel.from_pretrained("Marqo/marqo-fashionCLIP")
            self.processor = CLIPProcessor.from_pretrained("Marqo/marqo-fashionCLIP")
            self.vectors = np.load(vectors_path)
            self.items = self._load_closet(closet_path)
            logger.info(f"Successfully loaded {len(self.items)} items and their text embeddings.")
        except Exception as e:
            logger.warning(f"Failed to load Marqo-FashionCLIP or vectors. {e}")
            self.model = None
            self.vectors = None
            self.items = []

    def _load_closet(self, path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load closet JSON: {e}")
            return []

    def search_items(self, vector_search_query, top_k=10):
        """Pass 2: Searches the closet vector space using Cosine Similarity."""
        if not self.items or self.vectors is None or self.model is None:
            logger.error("Vectorizer or closet not initialized.")
            return []
            
        if not vector_search_query:
            return self.items[:top_k]
            
        logger.info(f"Encoding query: '{vector_search_query}'")
        import torch
        inputs = self.processor(text=[vector_search_query], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            query_vec = text_features[0].numpy()
        
        # Calculate exact cosine similarity using sklearn
        similarities = cosine_similarity([query_vec], self.vectors)[0]
        
        # Get indices of top_k most similar items
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_scores = similarities[top_indices]
        
        logger.info(f"Top 3 match scores: {top_scores[:3]}")
        return [self.items[i] for i in top_indices]

# Singleton instances setup by FastAPI later
closet_searcher = None
llm_client = None

def get_searcher():
    global closet_searcher
    if closet_searcher is None:
        closet_searcher = SemanticMatcher()
    return closet_searcher

def get_llm():
    global llm_client
    if llm_client is None:
        llm_client = OllamaClient()
    return llm_client
