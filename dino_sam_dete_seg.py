import os
import cv2
import numpy as np
import torch
import json
import torchvision
from torchvision.ops import box_convert
from transformers import BertModel
from PIL import Image

import rembg

from groundingdino.util.inference import load_image, load_model, predict
from segment_anything import SamPredictor, sam_model_registry
from classifier import load_classifier, predict_attributes
from jewelry_classifier import load_accessory_classifier, predict_accessory_attributes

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
            self, attention_mask=attention_mask, input_shape=input_shape, dtype=self.dtype
        )

    BertModel.get_head_mask = compat_get_head_mask
    BertModel.get_extended_attention_mask = compat_get_extended_attention_mask
    BertModel._groundingdino_v5_patch = True

def get_grounding_dino_predictions(img_cv2, prompt, model, device, box_thresh=0.15, text_thresh=0.10):
    """Runs GroundingDINO and converts boxes back to pixel coordinates"""
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    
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
    
    if len(boxes_xyxy) > 0:
        boxes_tensor = boxes_xyxy.clone().detach() if isinstance(boxes_xyxy, torch.Tensor) else torch.tensor(boxes_xyxy)
        scores_tensor = logits.clone().detach() if isinstance(logits, torch.Tensor) else torch.tensor(logits)
        keep_indices = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.80)
        
        boxes_xyxy = boxes_xyxy[keep_indices]
        logits = logits[keep_indices]
        phrases = [phrases[i] for i in keep_indices]
        
    boxes_xyxy = list(boxes_xyxy.cpu().numpy()) if isinstance(boxes_xyxy, torch.Tensor) else list(boxes_xyxy)
    return boxes_xyxy, phrases, list(logits)

def detect_people(image_bgr, model, device, base_output_dir, base_name):
    """Returns the valid persons found within the image."""
    print(f"[{base_name}] Stage 1 - Finding people...")
    p_boxes, p_phrases, p_logits = get_grounding_dino_predictions(
        image_bgr, "person.", model, device, box_thresh=0.10, text_thresh=0.10
    )
    
    img_h, img_w = image_bgr.shape[:2]
    total_area = img_h * img_w
    valid_p_boxes = []
    
    for box in p_boxes:
        x1, y1, x2, y2 = map(int, box)
        box_area = (x2 - x1) * (y2 - y1)
        if (box_area / total_area) > 0.02: 
            valid_p_boxes.append(box)

    if not valid_p_boxes:
        return []
        
    preview = image_bgr.copy()
    target_text_height = int(img_h * 0.05)
    font_scale = cv2.getFontScaleFromHeight(cv2.FONT_HERSHEY_SIMPLEX, target_text_height, thickness=3)

    for i, box in enumerate(valid_p_boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), max(3, int(img_h*0.005)))
        cv2.putText(preview, f"[{i}]", (x1+10, y1+target_text_height), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), max(3, int(img_h*0.005)))

    preview_dir = os.path.join(base_output_dir, "previews_for_selection")
    os.makedirs(preview_dir, exist_ok=True)
    preview_path = os.path.join(preview_dir, f"{base_name}_preview.jpg")
    cv2.imwrite(preview_path, preview)
    
    print(f"\n >>> ACTION REQUIRED <<< ")
    print(f"Check the file: {preview_path}")

    return valid_p_boxes

def remove_background(bgr_image, session):
    """Removes the background using rembg and returns a BGR image on a white background."""
    # rembg output is an RGBA image
    rgba_output = rembg.remove(bgr_image, session=session)
    
    # Convert transparent areas to purely white background so DINO/SAM don't get confused
    white_bg = np.full(rgba_output.shape, 255, dtype=np.uint8)
    alpha_channel = rgba_output[:, :, 3] / 255.0
    
    for c in range(3):
        white_bg[:, :, c] = (1 - alpha_channel) * white_bg[:, :, c] + alpha_channel * rgba_output[:, :, c]
        
    clean_bgr = white_bg[:, :, :3]
    return clean_bgr

def extract_and_classify_garments(
    clean_bgr, 
    output_dir, 
    model, 
    sam_predictor, 
    classifier_model, 
    jewelry_model,
    device, 
    img_name
):
    """Detects garments, runs SAM, and classifies the resulting isolated clips."""
    print(f"[{img_name}] Detecting garments and accessories...")
    
    TEXT_PROMPT = "shirt. top. sweater. t-shirt. sweatshirt. hoodie. pants. shorts. suit. jacket. dress. skirt. belt. bag. shoes. watch. jewelry. ring. bracelet. necklace. kurta. saree. lehenga. dhoti. lungi. panche. wrap skirt. sarong. dupatta. scarf. glasses."
    
    g_boxes, g_phrases, g_logits = get_grounding_dino_predictions(
        clean_bgr, TEXT_PROMPT, model, device, box_thresh=0.20, text_thresh=0.15
    )
    
    print(f"[{img_name}] Segmenting {len(g_boxes)} items...")
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    sam_predictor.set_image(clean_rgb)
    crop_h, crop_w = clean_bgr.shape[:2]
    
    saved_count = 0
    label_counts = {}
    saved_masks = []

    for box, phrase, score in zip(g_boxes, g_phrases, g_logits):
        banned_words = ['person', 'clothing', 'skin', 'leg', 'arm', 'face', 'head', 'hand', 'foot']
        if any(b in phrase.lower() for b in banned_words):
            continue

        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, min(x1, crop_w - 1)), max(0, min(y1, crop_h - 1))
        x2, y2 = max(0, min(x2, crop_w)), max(0, min(y2, crop_h))

        if x2 <= x1 or y2 <= y1:
            continue

        input_box = np.array([x1, y1, x2, y2])
        masks, scores, _ = sam_predictor.predict(box=input_box, multimask_output=False)
        mask = masks[0]
        
        # --- Pixel-Level Semantic Deduplication ---
        is_duplicate = False
        mask_area = mask.sum()
        if mask_area > 0:
            for prev_mask in saved_masks:
                intersection = np.logical_and(mask, prev_mask).sum()
                smaller_area = min(mask_area, prev_mask.sum())
                if smaller_area > 0 and (intersection / smaller_area) > 0.80:
                    is_duplicate = True
                    break
                    
        if is_duplicate:
            print(f" -> Ignored duplicate mask: {phrase} (Overlap > 80%)")
            continue

        result_mask = clean_bgr.copy()
        result_mask[~mask] = [255, 255, 255] # White background for the output clip
        
        # --- Tight Crop to SAM Mask ---
        # Instead of using DINO's box (which might be huge or misaligned),
        # we crop tightly around the actual pixels SAM found.
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0 or len(x_indices) == 0:
            continue
            
        my1, my2 = np.min(y_indices), np.max(y_indices)
        mx1, mx2 = np.min(x_indices), np.max(x_indices)
        
        # Add a small padding around the actual mask
        pad = 10
        my1 = max(0, my1 - pad)
        mx1 = max(0, mx1 - pad)
        my2 = min(crop_h, my2 + pad)
        mx2 = min(crop_w, mx2 + pad)
        
        if my2 <= my1 or mx2 <= mx1:
            continue
            
        final_garment_crop = result_mask[my1:my2, mx1:mx2]
        
        # Reject if the actual cropped image is too tiny (e.g. less than 30x30 pixels)
        if final_garment_crop.shape[0] < 30 or final_garment_crop.shape[1] < 30:
            continue
            
        # Reject if there are very few valid garment pixels (reduces noise)
        mask_true_pixels = mask.sum()
        if mask_true_pixels < 1000:
            continue
            
        try:
            JEWELRY_ITEMS = ['ring', 'necklace', 'earrings', 'bracelet', 'watch', 'glasses', 'jewelry', 'bag', 'belt']
            is_jewelry = any(item in phrase.lower() for item in JEWELRY_ITEMS)
            
            if is_jewelry:
                classifier_result = predict_accessory_attributes(final_garment_crop, jewelry_model)
            else:
                classifier_result = predict_attributes(final_garment_crop, classifier_model)
                
            g_type = classifier_result.get('garment_type', phrase).replace(" ", "_")
            g_color = classifier_result.get('color', '').replace(" ", "_").replace(",", "")
            clean_name = f"{g_type}_{g_color}" if g_color else g_type
            clean_name = clean_name.strip('_')
        except Exception as e:
            classifier_result = {"error": str(e)}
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
        
    try:
        debug_output = clean_bgr.copy()
        for box, phrase, score in zip(g_boxes, g_phrases, g_logits):
            hx1, hy1, hx2, hy2 = map(int, box)
            cv2.rectangle(debug_output, (hx1, hy1), (hx2, hy2), (255, 0, 0), 2)
            cv2.putText(debug_output, f"{phrase} {float(score):.2f}", (hx1, max(hy1-5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(output_dir, "groundingdino_boxes.jpg"), debug_output)
    except:
        pass

    return saved_count


def main():
    patch_groundingdino_for_transformers_v5()
    
    # FORCING CPU INFERENCE: Given the 4GB VRAM constraint, loading GroundingDINO, 
    # SAM, and EfficientNet alongside Llama 3B will instantly cause a CUDA Out-Of-Memory crash.
    device = "cpu"
    print("Using device:", device)

    base_output_dir = "garments"
    os.makedirs(base_output_dir, exist_ok=True)

    print("Loading GroundingDINO...")
    dino_model = load_model(
        "GroundingDINO_SwinB.cfg.py",
        "models/groundingdino_swinb_cogcoor.pth",
        device=device,
    )

    print("Loading SAM...")
    sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b.pth")
    sam.to(device)
    sam_predictor = SamPredictor(sam)

    print("Loading Classifiers...")
    classifier_model = load_classifier("models/best_model_v2.pth")
    jewelry_model = load_accessory_classifier("models/best_model_v2_Acc.pth")
    
    # Passing on RemBG since SAM handles removing the background natively
    # rembg_session = rembg.new_session("u2net_human_seg")

    input_folder = "inputs"
    os.makedirs(input_folder, exist_ok=True)
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"No images found in '{input_folder}'. Please add some and run again.")
        return

    for img_name in image_files:
        print(f"\n======================================")
        print(f"Processing: {img_name}")
        print(f"======================================")
        
        image_path = os.path.join(input_folder, img_name)
        base_name = os.path.splitext(img_name)[0]
        
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"Failed to load {image_path}")
            continue
            
        p_boxes = detect_people(image_bgr, dino_model, device, base_output_dir, base_name)
        if not p_boxes:
            print(f"[{img_name}] No people found in image.")
            continue
            
        if len(p_boxes) == 1:
            print(f"[{img_name}] Only 1 person detected. Auto-selecting Person [0].")
            choice_id = 0
        else:
            # Automate selection by picking the largest bounding box area
            largest_idx = 0
            largest_area = 0
            for idx, box in enumerate(p_boxes):
                x1, y1, x2, y2 = map(int, box)
                area = (x2 - x1) * (y2 - y1)
                if area > largest_area:
                    largest_area = area
                    largest_idx = idx
                    
            print(f"[{img_name}] Multiple people detected. Auto-selecting largest Person [{largest_idx}].")
            choice_id = largest_idx
                
        output_dir = os.path.join(base_output_dir, base_name, f"person_{choice_id}")
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Isolate the Person (Zoom in)
        px1, py1, px2, py2 = map(int, p_boxes[choice_id])
        pad = 20
        img_h, img_w = image_bgr.shape[:2]
        px1, py1 = max(0, px1 - pad), max(0, py1 - pad)
        px2, py2 = min(img_w, px2 + pad), min(img_h, py2 + pad)
        
        person_crop_bgr = image_bgr[py1:py2, px1:px2]
        
        # 2. Let SAM directly handle the background from the crop
        print(f"[{img_name}] Isolating Person [{choice_id}] and preparing for segmentation...")
        clean_bgr = person_crop_bgr.copy()
        cv2.imwrite(os.path.join(output_dir, "clean_person.png"), clean_bgr)
        
        # 3 & 4. Extract and Classify
        saved_count = extract_and_classify_garments(
            clean_bgr, output_dir, dino_model, sam_predictor, classifier_model, jewelry_model, device, img_name
        )
        print(f"[{img_name}] Finished extracting {saved_count} item(s) from Person [{choice_id}].")

    print("\nAll images processed.")

if __name__ == "__main__":
    main()
