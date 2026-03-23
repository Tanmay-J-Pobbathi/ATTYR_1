import os
import sys
import json
import shutil
import uuid
import subprocess
import dino_sam_dete_seg

def ingest(target_folder, closet_path="closet_1.json"):
    print(f"Starting ingestion from {target_folder} into {closet_path}...")
    
    # 1. Paths
    attyr_dir = "."
    inputs_dir = os.path.join(attyr_dir, "inputs")
    garments_dir = os.path.join(attyr_dir, "garments")
    
    os.makedirs(inputs_dir, exist_ok=True)
    os.makedirs(garments_dir, exist_ok=True)
    
    # Empty inputs cache
    for f in os.listdir(inputs_dir):
        fp = os.path.join(inputs_dir, f)
        if os.path.isfile(fp):
            os.remove(fp)
            
    # Empty existing garments cache to avoid duplicates
    if os.path.exists(garments_dir):
        shutil.rmtree(garments_dir)
    os.makedirs(garments_dir, exist_ok=True)
        
    # Copy targeted images inwards
    img_added = 0
    for f in os.listdir(target_folder):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            shutil.copy(os.path.join(target_folder, f), os.path.join(inputs_dir, f))
            img_added += 1
            
    if img_added == 0:
        print(f"Error: No images found in {target_folder}")
        return
        
    print(f"Copied {img_added} images into staging. Initiating DINO + SAM CV Pipeline natively...")
    
    # Run the pipeline headlessly mapped directly in local memory
    try:
        current_dir = os.getcwd()
        os.chdir(attyr_dir)
        dino_sam_dete_seg.main()
        os.chdir(current_dir)
    except Exception as e:
        print(f"Pipeline crashed natively with error: {e}. Exiting.")
        return
    
    print("CV Pipeline finished! Aggregating classification exports...")
    
    # Read existing closet
    if os.path.exists(closet_path):
        with open(closet_path, "r") as f:
            closet = json.load(f)
    else:
        closet = []
        
    # Determine current ID heights
    g_count = sum(1 for item in closet if item.get("id", "").startswith("G_"))
    a_count = sum(1 for item in closet if item.get("id", "").startswith("A_"))
    f_count = sum(1 for item in closet if item.get("id", "").startswith("F_"))
    
    new_items_count = 0
    
    # Crawl garments folder recursively
    for root, dirs, files in os.walk(garments_dir):
        for file in files:
            if file.endswith(".json"):
                json_path = os.path.join(root, file)
                with open(json_path, "r") as f:
                    data = json.load(f)
                
                if "error" in data:
                    print(f"Skipping {file} due to classifier error.")
                    continue
                    
                # Helper to handle nested dict vs flat string safely
                def get_val(key, default="unknown"):
                    val = data.get(key, default)
                    if isinstance(val, dict):
                        return str(val.get("label", default)).lower()
                    return str(val).lower()
                    
                garment_type = get_val("garment_type")
                
                shoes_list = ["formal_shoes", "loafers", "sneakers", "sandals", "running_shoes", "sports_shoes", "ethnic_jutti", "flip_flops", "shoes", "flats", "heels", "boots"]
                accessory_list = ["watch", "belt", "sunglasses", "hat", "cap", "backpack", "necklace", "ring", "bracelet", "earrings", "bag", "jewelry", "gym_bag", "scarf", "tie", "wallet"]
                
                # Assign core category and formatted ID sequence
                if garment_type in shoes_list:
                    category = "footwear"
                    f_count += 1
                    item_id = f"F_{f_count:03d}"
                elif garment_type in accessory_list:
                    category = "accessory"
                    a_count += 1
                    item_id = f"A_{a_count:03d}"
                else:
                    category = "clothing"
                    g_count += 1
                    item_id = f"G_{g_count:03d}"
                
                new_item = {
                    "id": item_id,
                    "category": category,
                    "garment_type": garment_type,
                    "color": get_val("color"),
                    "usage": get_val("usage", "casual"),
                    "gender": get_val("gender", "men"),
                    "material": "unknown",
                    "pattern": "unknown",
                    "fit": "unknown"
                }
                
                # Add optional confidence metadata if desired
                confidence = data.get("confidence")
                if confidence:
                    new_item["confidence"] = confidence
                
                closet.append(new_item)
                new_items_count += 1
                
    # Save the expanded database back
    with open(closet_path, "w") as f:
        json.dump(closet, f, indent=4)
        
    # --- Archive the CV Pipeline Visual Logs ---
    import time
    visual_logs_dir = os.path.join(attyr_dir, "visual_logs")
    os.makedirs(visual_logs_dir, exist_ok=True)
    timestamp = str(int(time.time()))
    archive_dir = os.path.join(visual_logs_dir, f"batch_{timestamp}")
    shutil.copytree(garments_dir, archive_dir)
    print(f"Archived visual processing logs to: {archive_dir}")
        
    print(f"\n=========================================")
    print(f"SUCCESS! Extracted and appended {new_items_count} new garments/accessories to {closet_path}.")
    
    # Note: We won't auto-index closet.json because we are currently staging these to a separate file!
    # If you want closet_1 to become the new master, you can manually rename it and index later.
    
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest_images.py <path_to_image_folder>")
    else:
        ingest(sys.argv[1])
