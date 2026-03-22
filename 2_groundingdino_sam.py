import os
import cv2
import numpy as np
import torch
import json
from torchvision.ops import box_convert
from transformers import BertModel
from PIL import Image

from groundingdino.util.inference import load_image, load_model, predict
from segment_anything import SamPredictor, sam_model_registry
from classifier import load_classifier, predict_attributes


def patch_groundingdino_for_transformers_v5():
    """Restore helpers that GroundingDINO expects from older transformers releases."""
    if getattr(BertModel, "_groundingdino_v5_patch", False):
        return

    def compat_get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is None:
            return [None] * num_hidden_layers

        if head_mask.dim() == 1:
            head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        else:
            raise ValueError(f"head_mask must be 1D or 2D, got shape {tuple(head_mask.shape)}")

        head_mask = head_mask.to(dtype=self.dtype)
        if is_attention_chunked:
            head_mask = head_mask.unsqueeze(-1)
        return head_mask

    original_get_extended_attention_mask = BertModel.get_extended_attention_mask

    def compat_get_extended_attention_mask(self, attention_mask, input_shape, device=None):
        return original_get_extended_attention_mask(
            self,
            attention_mask=attention_mask,
            input_shape=input_shape,
            dtype=self.dtype,
        )

    BertModel.get_head_mask = compat_get_head_mask
    BertModel.get_extended_attention_mask = compat_get_extended_attention_mask
    BertModel._groundingdino_v5_patch = True


patch_groundingdino_for_transformers_v5()

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

sam_checkpoint = "models/sam_vit_b.pth"
base_output_dir = "garments"
os.makedirs(base_output_dir, exist_ok=True)

# --------------------------------
# Load Models Once
# --------------------------------

print("Loading GroundingDINO...")
model = load_model(
    "GroundingDINO_SwinB.cfg.py",
    "models/groundingdino_swinb_cogcoor.pth",
    device=device,
)

print("Loading SAM...")
sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
sam.to(device)
predictor = SamPredictor(sam)

print("Loading Classifier...")
classifier_model = load_classifier("models/best_model_v2.pth")

# --------------------------------
# Helper Functions
# --------------------------------

import torchvision

def get_grounding_dino_predictions(img_cv2, prompt, box_thresh, text_thresh):
    """Runs GroundingDINO and converts boxes back to pixel coordinates"""
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    
    # GND uses a specific normalization function for images internally, let's replicate load_image logic over cv2 matrices
    from groundingdino.datasets import transforms as T
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img_pil = Image.fromarray(img_rgb)
    img_tensor, _ = transform(img_pil, None)

    boxes, logits, phrases = predict(
        model=model,
        image=img_tensor,
        caption=prompt,
        box_threshold=box_thresh,
        text_threshold=text_thresh,
        device=device,
    )
    
    height, width = img_cv2.shape[:2]
    boxes_xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy")
    boxes_xyxy = boxes_xyxy * torch.tensor([width, height, width, height], dtype=boxes_xyxy.dtype)
    
    # Apply Non-Maximum Suppression (NMS) to eliminate duplicate/highly overlapping boxes
    if len(boxes_xyxy) > 0:
        boxes_tensor = boxes_xyxy.clone().detach() if isinstance(boxes_xyxy, torch.Tensor) else torch.tensor(boxes_xyxy)
        scores_tensor = logits.clone().detach() if isinstance(logits, torch.Tensor) else torch.tensor(logits)
        
        keep_indices = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.80)
        
        boxes_xyxy = boxes_xyxy[keep_indices]
        logits = logits[keep_indices]
        phrases = [phrases[i] for i in keep_indices]
        
    boxes_xyxy = list(boxes_xyxy.cpu().numpy()) if isinstance(boxes_xyxy, torch.Tensor) else list(boxes_xyxy)
    logits = list(logits)
    phrases = list(phrases)
    
    return boxes_xyxy, phrases, logits

# --------------------------------
# Process All Images
# --------------------------------
input_folder = "inputs"
if not os.path.exists(input_folder):
    os.makedirs(input_folder)

image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if len(image_files) == 0:
    print(f"No images found in '{input_folder}'. Please add some and run again.")

for img_name in image_files:
    print(f"\n======================================")
    print(f"Processing: {img_name}")
    print(f"======================================")
    
    image_path = os.path.join(input_folder, img_name)
    base_name = os.path.splitext(img_name)[0]
    
    # Read original image directly
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"Failed to load {image_path}")
        continue
    
    # --------------------------------
    # STAGE 1: Detect Persons
    # --------------------------------
    print(f"[{img_name}] Stage 1 - Finding people...")
    person_prompt = "person."
    p_boxes, p_phrases, p_logits = get_grounding_dino_predictions(
        image_bgr, 
        prompt=person_prompt, 
        box_thresh=0.10, # lowered heavily to ensure occluded/background people are found
        text_thresh=0.10
    )
    
    # Filter out "toys" and false positives by enforcing a 2% minimum image area for a "person"
    img_h, img_w = image_bgr.shape[:2]
    total_area = img_h * img_w
    valid_p_boxes = []
    
    for box in p_boxes:
        x1, y1, x2, y2 = map(int, box)
        box_area = (x2 - x1) * (y2 - y1)
        if (box_area / total_area) > 0.02: # Must be larger than 2% of the image
            valid_p_boxes.append(box)
            
    p_boxes = valid_p_boxes

    if len(p_boxes) == 0:
        print(f"[{img_name}] No people found in image.")
        continue
        
    # Draw preview UI
    preview = image_bgr.copy()
    img_h, img_w = preview.shape[:2]
    target_text_height = int(img_h * 0.05) # 5% of height
    font_scale = cv2.getFontScaleFromHeight(cv2.FONT_HERSHEY_SIMPLEX, target_text_height, thickness=3)

    for i, box in enumerate(p_boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), max(3, int(img_h*0.005)))
        cv2.putText(preview, f"[{i}]", (x1+10, y1+target_text_height), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), max(3, int(img_h*0.005)))

    preview_dir = os.path.join(base_output_dir, "previews_for_selection")
    os.makedirs(preview_dir, exist_ok=True)
    preview_path = os.path.join(preview_dir, f"{base_name}_preview.jpg")
    cv2.imwrite(preview_path, preview)
    
    if len(p_boxes) == 1:
        print(f"[{img_name}] Only 1 person detected. Auto-selecting Person [0].")
        choice_id = 0
    else:
        # Interactive UI Block
        print(f"\n >>> ACTION REQUIRED <<< ")
        print(f"Check the file: {preview_path}")
        choice_str = input(f"Enter the person ID (0 to {len(p_boxes)-1}) to analyze, or type 'skip': ").strip().lower()
        
        if choice_str == 'skip': continue
        try:
            choice_id = int(choice_str)
            if choice_id < 0 or choice_id >= len(p_boxes):
                raise ValueError()
        except:
            print("Invalid selection. Skipping image.")
            continue
        
    # --------------------------------
    # STAGE 2: Isolate Person, Rembg, and Extract Clothes
    # --------------------------------
    output_dir = os.path.join(base_output_dir, base_name, f"person_{choice_id}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Isolate the Person (Zoom in) and prep for Rembg
    print(f"[{img_name}] Isolating Person [{choice_id}] and preparing for specialized human segmentation...")
    
    px1, py1, px2, py2 = map(int, p_boxes[choice_id])
    
    # Add a bit of padding around the person so Rembg/DINO doesn't clip them
    pad = 20
    px1 = max(0, px1 - pad)
    py1 = max(0, py1 - pad)
    px2 = min(img_w, px2 + pad)
    py2 = min(img_h, py2 + pad)
    
    # Crop the raw image around the target person
    person_crop_bgr = image_bgr[py1:py2, px1:px2]
    
    # 2. Extract Clothes from the Direct Crop
    # We rely entirely on SAM to drop the background later.
    clean_bgr = person_crop_bgr.copy()
    
    cv2.imwrite(os.path.join(output_dir, "clean_person.png"), clean_bgr)
    
    # 3. Detect Garments on the zoomed-in crop
    print(f"[{img_name}] Detecting garments and accessories...")
    # Expanded prompt to catch explicit small items.
    # Reverting 'finger ring' back to 'ring' because GroundingDINO splits words and will output a 'finger' instead.
    # Lowercasing 'Watch' because the model uses lowercase tokenization.
    # Adding descriptive synonyms like 'wrap skirt' and 'sarong' for 'lungi'/Indian wear.
    # Added sweater/sweatshirt/hoodie to ensure thick tops are caught instead of being missed as just 'shirt'.
    TEXT_PROMPT = "shirt. top. sweater. t-shirt. sweatshirt. hoodie. pants. shorts. suit. jacket. dress. skirt. belt. bag. shoes. watch. jewelry. ring. bracelet. necklace. kurta. saree. lehenga. dhoti. lungi. panche. wrap skirt. sarong. dupatta. scarf. glasses."
    
    g_boxes, g_phrases, g_logits = get_grounding_dino_predictions(
        clean_bgr,
        prompt=TEXT_PROMPT, 
        box_thresh=0.15, # Lowered to ensure white sweaters/shirts are not skipped
        text_thresh=0.10 # Lowered to improve coverage
    )
    
    # 5. Segment and Export
    print(f"[{img_name}] Segmenting {len(g_boxes)} items after deduplication...")
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(clean_rgb)
    crop_h, crop_w = clean_bgr.shape[:2]
    
    saved_count = 0
    label_counts = {}
    saved_masks = [] # Store binary masks to perform pixel-level deduplication

    for box, phrase, score in zip(g_boxes, g_phrases, g_logits):
        # Ignore boxes that caught the entire person, generic clothing, or body parts
        banned_words = ['person', 'clothing', 'skin', 'leg', 'arm', 'face', 'head', 'hand', 'foot']
        if any(b in phrase.lower() for b in banned_words):
            continue

        x1, y1, x2, y2 = map(int, box)
        x1 = max(0, min(x1, crop_w - 1))
        y1 = max(0, min(y1, crop_h - 1))
        x2 = max(0, min(x2, crop_w))
        y2 = max(0, min(y2, crop_h))

        if x2 <= x1 or y2 <= y1:
            continue

        input_box = np.array([x1, y1, x2, y2])
        masks, scores, _ = predictor.predict(box=input_box, multimask_output=False)
        mask = masks[0]
        
        # --- Pixel-Level Semantic Deduplication ---
        # If this new mask shares > 80% of its area with an already saved mask, we consider it a false duplicate (e.g. kurta vs shirt)
        is_duplicate = False
        mask_area = mask.sum()
        for prev_mask in saved_masks:
            intersection = np.logical_and(mask, prev_mask).sum()
            smaller_area = min(mask_area, prev_mask.sum())
            if smaller_area > 0 and (intersection / smaller_area) > 0.80:
                is_duplicate = True
                break
                
        if is_duplicate:
            print(f" -> Ignored duplicate mask: {phrase} (Overlap > 80%)")
            continue
        # ------------------------------------------

        result_mask = clean_bgr.copy()
        # Set pixels NOT in the mask (background) to white
        result_mask[~mask] = [255, 255, 255]
        
        # Finally, crop down to the bounding box
        final_garment_crop = result_mask[y1:y2, x1:x2]

        if final_garment_crop.size == 0:
            continue
            
        # Reject extremely small or empty masks generated from cross-classifications
        mask_true_pixels = np.sum(mask[y1:y2, x1:x2])
        if mask_true_pixels < 150:
            continue
            
        # Run Classifier on the final crop
        try:
            classifier_result = predict_attributes(final_garment_crop, classifier_model)
            
            # Use classifier result for naming if available
            g_type = classifier_result.get('garment_type', phrase).replace(" ", "_")
            g_color = classifier_result.get('color', '').replace(" ", "_").replace(",", "")
            
            # Create a descriptive name like "lehenga_teal"
            clean_name = f"{g_type}_{g_color}" if g_color else g_type
            clean_name = clean_name.strip('_')
            
        except Exception as e:
            classifier_result = {"error": str(e)}
            # Fallback to GroundingDINO phrase
            clean_name = phrase.replace(" ", "_").strip()
            
        count = label_counts.get(clean_name, 0)
        label_counts[clean_name] = count + 1

        save_path = os.path.join(output_dir, f"{clean_name}_{count}.png")
        json_path = os.path.join(output_dir, f"{clean_name}_{count}.json")
        
        cv2.imwrite(save_path, final_garment_crop)
        
        with open(json_path, "w") as f:
            json.dump(classifier_result, f, indent=4)
            
        print(f" -> Saved: {save_path} | crop source: '{phrase}' | Dino score={float(score):.3f}")
        if "error" not in classifier_result:
            print(f"    Classified: {classifier_result.get('garment_type')} | {classifier_result.get('color')} | {classifier_result.get('usage')} | {classifier_result.get('gender')}")
        else:
            print(f"    Classifier Error: {classifier_result['error']}")

        saved_count += 1
        saved_masks.append(mask)
        
    # Draw debug GroundingDINO boxes on the clean crop just in case
    try:
        debug_output = clean_bgr.copy()
        for box, phrase, score in zip(g_boxes, g_phrases, g_logits):
            hx1, hy1, hx2, hy2 = map(int, box)
            cv2.rectangle(debug_output, (hx1, hy1), (hx2, hy2), (255, 0, 0), 2)
            cv2.putText(debug_output, f"{phrase} {float(score):.2f}", (hx1, max(hy1-5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(output_dir, "groundingdino_boxes.jpg"), debug_output)
    except:
        pass

    print(f"[{img_name}] Finished extracting {saved_count} item(s) from Person [{choice_id}].")
    
print("\nAll images processed.")
