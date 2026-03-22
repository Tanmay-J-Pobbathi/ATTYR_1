import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from jewelry_classifier import FashionDinoModel

# ══════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════
DATA_DIR = "dataset" # Put your 'train' and 'val' folders inside here
BATCH_SIZE = 16  # Lowered from 32 to prevent GPU Out-of-Memory crashes
EPOCHS = 10
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"Using device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ WARNING: CUDA not detected! Training is falling back to CPU, which will be slow and overheat your laptop.")
    
    # 1. Image Preprocessing for DINOv2
    # DINOv2 requires 224x224 crops with specific ImageNet normalization
    preprocess_train = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 2. Load Datasets
    # Your dataset should be sorted: dataset/train/garment_class_name/img.jpg
    train_dir = os.path.join(DATA_DIR, 'train')
    if not os.path.exists(train_dir):
        print(f"Error: {train_dir} not found. Please organize your data into dataset/train/label_folders.")
        return

    train_dataset = datasets.ImageFolder(train_dir, transform=preprocess_train)
    # Reduced num_workers to 0 (default) to prevent Windows multiprocessing from maxing out laptop CPU & thermals
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # 3. Save the actual labels dynamically!
    # Because you deleted label_encoders.json, we will generate it from your folder names!
    garment_classes = train_dataset.classes
    print(f"Detected {len(garment_classes)} Garment/Jewelry Classes: {garment_classes}")
    
    # We will hardcode some base fields for color/usage/gender or you can define them here.
    # To keep it simple, we save only what we know, or you can expand this.
    encoders = {
        "garment": garment_classes,
        "color": ["black", "white", "gold", "silver", "red", "blue", "green"], # Example placeholder
        "usage": ["casual", "party", "formal", "ethnic"],
        "gender": ["men", "women", "unisex"]
    }
    
    os.makedirs("models", exist_ok=True)
    with open("models/jewelry_label_encoders.json", "w") as f:
        json.dump(encoders, f, indent=4)
    print("✅ Created new jewelry_label_encoders.json based on your dataset folders.")

    # 4. Load DINOv2 Classifier
    # We initialize the model with the exact number of classes you just loaded.
    model = FashionDinoModel(
        n_garment=len(encoders["garment"]),
        n_color=len(encoders["color"]),
        n_usage=len(encoders["usage"]),
        n_gender=len(encoders["gender"])
    ).to(DEVICE)
    
    # 5. Setup Optimizer and Loss
    # We ONLY optimize the parameters that require gradients (our linear heads!)
    # DINOv2 backbone is frozen so it won't be trained.
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # 6. Training Loop
    print("Starting Training...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward pass (model returns 4 outputs, we only train garment for this simple script natively)
            g_out, c_out, u_out, gn_out = model(images)
            
            # Calculate loss for garment prediction
            loss = criterion(g_out, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            # Track accuracy
            _, preds = torch.max(g_out, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total * 100
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | Garment Acc: {epoch_acc:.2f}%")

    print("Training Complete!")
    torch.save(model.state_dict(), "models/best_jewelry_model.pth")
    print("✅ Saved weights to models/best_jewelry_model.pth")

if __name__ == "__main__":
    main()
