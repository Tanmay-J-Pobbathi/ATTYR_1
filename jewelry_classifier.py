import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2

ENCODER_PATH = "models/jewelry_label_encoders.json"
# FORCING CPU INFERENCE: Prevents 4GB VRAM crash during multi-model parallel inference
DEVICE = torch.device("cpu")

if os.path.exists(ENCODER_PATH):
    with open(ENCODER_PATH, 'r') as f:
        encoders = json.load(f)
    TYPE_CLASSES     = encoders.get('garment', [])
    COLOR_CLASSES    = encoders.get('color', [])
    USAGE_CLASSES    = encoders.get('usage', [])
    GENDER_CLASSES   = encoders.get('gender', [])
else:
    TYPE_CLASSES, COLOR_CLASSES, USAGE_CLASSES, GENDER_CLASSES = [], [], [], []

from classifier import FashionMultiOutputModel

def load_accessory_classifier(model_path="models/best_model_v2_Acc.pth"):
    print("Loading ATTYR Accessory Classifier...")
    model = FashionMultiOutputModel(
        n_garment = len(TYPE_CLASSES),
        n_color   = len(COLOR_CLASSES),
        n_usage   = len(USAGE_CLASSES),
        n_gender  = len(GENDER_CLASSES),
    ).to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"[SUCCESS] Accessory model loaded from {model_path}")
    except Exception as e:
        print(f"[WARNING] Could not load accessory model. Error: {e}")
    model.eval()
    return model

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

@torch.no_grad()
def predict_accessory_attributes(image_bgr: np.ndarray, model: nn.Module) -> dict:
    if len(TYPE_CLASSES) == 0:
        return {"error": "Accessory label encoders missing."}
        
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    tensor = preprocess(pil_image).unsqueeze(0).to(DEVICE)
    
    t_out, c_out, u_out, g_out = model(tensor)
    
    t_probs = torch.softmax(t_out, dim=1)[0].cpu()
    c_probs = torch.softmax(c_out, dim=1)[0].cpu()
    u_probs = torch.softmax(u_out, dim=1)[0].cpu()
    g_probs = torch.softmax(g_out, dim=1)[0].cpu()

    # Get top 1 index
    t_idx = t_probs.argmax().item()
    c_idx = c_probs.argmax().item()
    u_idx = u_probs.argmax().item()
    g_idx = g_probs.argmax().item()

    accessory_type = TYPE_CLASSES[t_idx]
    
    result = {
        # Mapping to garment_type so that dino_sam_dete_seg.py doesn't break string formatting
        "garment_type": accessory_type,
        "accessory_type": accessory_type, 
        "color":        COLOR_CLASSES[c_idx] if len(COLOR_CLASSES) > 0 else "unknown",
        "usage":        USAGE_CLASSES[u_idx] if len(USAGE_CLASSES) > 0 else "unknown",
        "gender":       GENDER_CLASSES[g_idx] if len(GENDER_CLASSES) > 0 else "unknown",
        "confidence": {
            "type": round(t_probs[t_idx].item() * 100, 2),
            "color": round(c_probs[c_idx].item() * 100, 2),
            "usage": round(u_probs[u_idx].item() * 100, 2),
            "gender": round(g_probs[g_idx].item() * 100, 2)
        }
    }
    return result
