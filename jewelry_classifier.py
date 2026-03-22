import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2

ENCODER_PATH = "accessories_model/label_encoders.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if os.path.exists(ENCODER_PATH):
    with open(ENCODER_PATH, 'r') as f:
        encoders = json.load(f)
    TYPE_CLASSES     = encoders.get('accessory_type', [])
    COLOR_CLASSES    = encoders.get('color', [])
    MATERIAL_CLASSES = encoders.get('material', [])
else:
    TYPE_CLASSES, COLOR_CLASSES, MATERIAL_CLASSES = [], [], []

class AccessoryMultiOutputModel(nn.Module):
    def __init__(self, n_type, n_color, n_material):
        super().__init__()
        base = models.efficientnet_v2_m(weights=None)
        self.backbone   = nn.Sequential(*list(base.children())[:-1])
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.head_type     = nn.Linear(512, n_type)
        self.head_color    = nn.Linear(512, n_color)
        self.head_material = nn.Linear(512, n_material)

    def forward(self, x):
        features = self.backbone(x)
        features = self.bottleneck(features)
        return (
            self.head_type(features),
            self.head_color(features),
            self.head_material(features),
        )

def load_accessory_classifier(model_path="accessories_model/best_model_v2.pth"):
    print("Loading ATTYR Accessory Classifier...")
    model = AccessoryMultiOutputModel(
        n_type     = len(TYPE_CLASSES),
        n_color    = len(COLOR_CLASSES),
        n_material = len(MATERIAL_CLASSES),
    ).to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"✅ Accessory model loaded from {model_path}")
    except Exception as e:
        print(f"⚠️ Warning: Could not load accessory model. Error: {e}")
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
    
    t_out, c_out, m_out = model(tensor)
    
    t_probs = torch.softmax(t_out, dim=1)[0].cpu()
    c_probs = torch.softmax(c_out, dim=1)[0].cpu()
    m_probs = torch.softmax(m_out, dim=1)[0].cpu()

    # Get top 1 index
    t_idx = t_probs.argmax().item()
    c_idx = c_probs.argmax().item()
    m_idx = m_probs.argmax().item()

    accessory_type = TYPE_CLASSES[t_idx]
    
    result = {
        # Mapping to garment_type so that dino_sam_dete_seg.py doesn't break string formatting
        "garment_type": accessory_type,
        "accessory_type": accessory_type, 
        "color":        COLOR_CLASSES[c_idx] if len(COLOR_CLASSES) > 0 else "unknown",
        "material":     MATERIAL_CLASSES[m_idx] if len(MATERIAL_CLASSES) > 0 else "unknown",
        "confidence": {
            "type": round(t_probs[t_idx].item() * 100, 2),
            "color": round(c_probs[c_idx].item() * 100, 2),
            "material": round(m_probs[m_idx].item() * 100, 2)
        }
    }
    return result
