import json
import numpy as np
import logging
import os

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def generate_style_narrative(item):
    """
    Converts a JSON item into a rich style narrative for the CLIP text encoder.
    Example: 'A brown oversized lehenga made of wool for ethnic wear.'
    """
    color = item.get("color", "")
    fit = item.get("fit", "")
    garment = item.get("garment_type", "clothing item")
    material = item.get("material", "")
    usage = item.get("usage", "")
    pattern = item.get("pattern", "")

    # Build base sentence
    desc_parts = []
    if color: desc_parts.append(color)
    if fit: desc_parts.append(fit)
    desc_parts.append(garment)
    
    # Strip spaces
    parts_str = " ".join([p.strip() for p in desc_parts if p.strip()])
    narrative = f"A {parts_str}"
    
    if material:
        narrative += f" made of {material}"
        
    if usage:
        narrative += f" for {usage} wear"
        
    if pattern and pattern.lower() != "solid" and pattern.lower() != "plain":
        narrative += f" with a {pattern} pattern"
        
    narrative += "."
    
    # Clean up any double spaces
    return " ".join(narrative.split())

def main():
    # Setup paths
    base_dir = "e:/OfficeE/MajorProject"
    closet_path = os.path.join(base_dir, "closet.json")
    output_path = os.path.join(base_dir, "closet_vectors.npy")
    
    logger.info(f"Loading closet from {closet_path}")
    try:
        with open(closet_path, "r") as f:
            closet = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load closet: {e}")
        return

    narratives = [generate_style_narrative(item) for item in closet]
    
    logger.info("Sample Narratives:")
    for n in narratives[:3]:
        logger.info(f" - {n}")
        
    try:
        from transformers import CLIPProcessor, CLIPModel
        import torch
    except ImportError:
        logger.error("transformers or torch is not installed. Please run: pip install transformers torch")
        return

    logger.info("Loading Marqo-FashionCLIP model... (This may take a moment to download)")
    try:
        model = CLIPModel.from_pretrained("Marqo/marqo-fashionCLIP")
        processor = CLIPProcessor.from_pretrained("Marqo/marqo-fashionCLIP")
    except Exception as e:
        logger.error(f"Failed to load Marqo-FashionCLIP: {e}")
        return
    
    logger.info(f"Encoding {len(narratives)} items into dense vectors in batches...")
    
    batch_size = 32
    all_embeddings = []
    
    for i in range(0, len(narratives), batch_size):
        batch_texts = narratives[i:i+batch_size]
        inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
            # Normalize the vectors for cosine similarity
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            all_embeddings.append(text_features.numpy())
            
    embeddings = np.vstack(all_embeddings)
    
    logger.info(f"Embeddings shape: {embeddings.shape}")
    
    logger.info(f"Saving vectors to {output_path}...")
    np.save(output_path, embeddings)
    logger.info("Done! The vector index is ready for the Fast API backend.")

if __name__ == "__main__":
    main()
