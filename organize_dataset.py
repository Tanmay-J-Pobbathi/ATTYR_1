import os
import shutil

def organize_hf_dataset():
    raw_dir = "dataset/raw_jewelry"
    target_dir = "dataset/train"
    
    os.makedirs(target_dir, exist_ok=True)
    
    # HuggingFace datasets often have train/test/val splits
    splits = ["train", "test", "validation"]
    
    moved_count = 0
    
    for split in splits:
        split_path = os.path.join(raw_dir, split)
        if not os.path.exists(split_path):
            continue
            
        for class_name in os.listdir(split_path):
            class_path = os.path.join(split_path, class_name)
            if not os.path.isdir(class_path):
                continue
                
            # Convert class name to lowercase to match the typical attyr format (e.g. "Earrings" -> "earrings")
            clean_class_name = class_name.lower().strip()
            target_class_path = os.path.join(target_dir, clean_class_name)
            
            os.makedirs(target_class_path, exist_ok=True)
            
            for img_name in os.listdir(class_path):
                src = os.path.join(class_path, img_name)
                # Ensure unique filenames in case Train and Test have identical names
                dst = os.path.join(target_class_path, f"{split}_{img_name}")
                
                try:
                    shutil.move(src, dst)
                    moved_count += 1
                except Exception as e:
                    print(f"Failed to move {src}: {e}")

    print(f"✅ Successfully moved and lowercased {moved_count} images into {target_dir}")
    print("You can now safely delete the 'dataset/raw_jewelry' folder.")

if __name__ == "__main__":
    organize_hf_dataset()
