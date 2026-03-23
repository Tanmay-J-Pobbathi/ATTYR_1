import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2

# ══════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════
ENCODER_PATH = "models/label_encoders.json"
IMG_SIZE     = 224
# FORCING CPU INFERENCE: Prevents 4GB VRAM crash during multi-model parallel inference
DEVICE       = torch.device("cpu")

# Load encoders
with open(ENCODER_PATH, 'r') as f:
    encoders = json.load(f)

GARMENT_CLASSES = encoders['garment']
COLOR_CLASSES   = encoders['base_color']
USAGE_CLASSES   = encoders['usage']
GENDER_CLASSES  = encoders['gender']

# ══════════════════════════════════════════════════════════
# OVERRIDE MAPS
# ══════════════════════════════════════════════════════════
GENDER_OVERRIDE = {
    # women only
    "saree":        "women",
    "blouse":       "women",
    "lehenga":      "women",
    "dupatta":      "women",
    "skirts":       "women",
    "leggings":     "women",
    "nightwear":    "women",
    # men only
    "sherwani":     "men",
    "nehru_jacket": "men",
    "dhoti":        "men",
}

USAGE_OVERRIDE = {
    "innerwear":     "casual",
    "nightwear":     "casual",
    "shorts":        "casual",
    "sweatshirts":   "casual",
    "leggings":      "casual",

    "saree":         "ethnic",
    "blouse":        "ethnic",
    "lehenga":       "ethnic",
    "dupatta":       "ethnic",
    "sherwani":      "ethnic",
    "nehru_jacket":  "ethnic",
    "dhoti":         "ethnic",
}

# ══════════════════════════════════════════════════════════
# CONFIDENCE ADJUSTMENTS (Heuristics)
# ══════════════════════════════════════════════════════════
# If the model is confused between these pairs, we apply a multiplier
# to favor the more visually distinct or common one.
GARMENT_BOOST = {
    # If it looks like a lehenga or saree, it's often a saree (in this specific dataset context/user testing)
    "saree": 1.15,
    "lehenga": 0.85
}

# ══════════════════════════════════════════════════════════
# MODEL DEFINITION
# ══════════════════════════════════════════════════════════
class FashionMultiOutputModel(nn.Module):
    def __init__(self, n_garment, n_color, n_usage, n_gender):
        super().__init__()
        base = models.efficientnet_v2_m(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.head_garment = nn.Linear(512, n_garment)
        self.head_color   = nn.Linear(512, n_color)
        self.head_usage   = nn.Linear(512, n_usage)
        self.head_gender  = nn.Linear(512, n_gender)

    def forward(self, x):
        features = self.backbone(x)
        features = self.bottleneck(features)
        return (
            self.head_garment(features),
            self.head_color(features),
            self.head_usage(features),
            self.head_gender(features),
        )

# ══════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════
def load_classifier(model_path="models/best_model_v2.pth"):
    print("Loading ATTYR EfficientNetV2 Classifier...")
    model = FashionMultiOutputModel(
        n_garment = len(GARMENT_CLASSES),
        n_color   = len(COLOR_CLASSES),
        n_usage   = len(USAGE_CLASSES),
        n_gender  = len(GENDER_CLASSES),
    ).to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"[SUCCESS] Classifer model loaded from {model_path}")
    except Exception as e:
        print(f"[WARNING] Could not load EfficientNet weights! {e}")
    model.eval()
    return model

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

@torch.no_grad()
def predict_attributes(image_bgr: np.ndarray, model: nn.Module, top_k: int = 3) -> dict:
    """
    Predict attributes for a BGR image crop from OpenCV.
    Assumes background pixels are (255, 255, 255).
    """
    # Convert OpenCV BGR to PIL RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    
    # Preprocess
    tensor = preprocess(pil_image).unsqueeze(0).to(DEVICE)
    
    # Forward pass
    g_out, c_out, u_out, gn_out = model(tensor)
    
    # Softmax
    g_probs  = torch.softmax(g_out,  dim=1)[0].cpu()
    c_probs  = torch.softmax(c_out,  dim=1)[0].cpu()
    u_probs  = torch.softmax(u_out,  dim=1)[0].cpu()
    gn_probs = torch.softmax(gn_out, dim=1)[0].cpu()

    # Apply heuristic boosts completely detached from graph
    for idx, class_name in enumerate(GARMENT_CLASSES):
        if class_name in GARMENT_BOOST:
            g_probs[idx] *= GARMENT_BOOST[class_name]
            
    # Re-normalize just in case
    g_probs = g_probs / g_probs.sum()

    # Top Garment
    g_topk_vals, g_topk_idx = g_probs.topk(min(top_k, len(GARMENT_CLASSES)))
    garment_topk = [
        {
            "label":      GARMENT_CLASSES[idx.item()],
            "confidence": round(val.item() * 100, 2)
        }
        for val, idx in zip(g_topk_vals, g_topk_idx)
    ]

    # Top Color
    c_topk_vals, c_topk_idx = c_probs.topk(3)
    color_topk = [
        {
            "label":      COLOR_CLASSES[idx.item()],
            "confidence": round(val.item() * 100, 2)
        }
        for val, idx in zip(c_topk_vals, c_topk_idx)
    ]

    u_idx  = u_probs.argmax().item()
    gn_idx = gn_probs.argmax().item()

    # Base predictions
    predicted_garment = GARMENT_CLASSES[g_topk_idx[0].item()]
    predicted_gender  = GENDER_CLASSES[gn_idx]
    predicted_usage   = USAGE_CLASSES[u_idx]

    gender_overridden = False
    usage_overridden = False

    # Overrides
    if predicted_garment in GENDER_OVERRIDE:
        predicted_gender  = GENDER_OVERRIDE[predicted_garment]
        gender_overridden = True

    if predicted_garment in USAGE_OVERRIDE:
        predicted_usage  = USAGE_OVERRIDE[predicted_garment]
        usage_overridden = True

    top_garment_conf = g_topk_vals[0].item() * 100
    low_confidence   = top_garment_conf < 40.0

    result = {
        "garment_type": predicted_garment,
        "color":        COLOR_CLASSES[c_topk_idx[0].item()],
        "usage":        predicted_usage,
        "gender":       predicted_gender,

        "confidence": {
            "garment": round(top_garment_conf, 2),
            "color":   round(c_topk_vals[0].item() * 100, 2),
            "usage":   round(u_probs[u_idx].item() * 100, 2),
            "gender":  round(gn_probs[gn_idx].item() * 100, 2),
        },

        "garment_top3":           garment_topk,
        "color_top3":             color_topk,
        "gender_overridden":      gender_overridden,
        "usage_overridden":       usage_overridden,
        "low_confidence_warning": low_confidence,
    }

    return result
