# ATTYR_1: AI-Tailored-To-You-Recommendation

Welcome to the computer vision pipeline for the ATTYR system. This repository contains the code for object detection, precise segmentation, and classification of garments and jewelry.

## ⚙️ Prerequisites
* **Python:** Version 3.10 is highly recommended.
* **Git:** To clone the repository.

## 🚀 Installation & Setup

To get this pipeline running on your local machine, follow these exact steps:

**1. Clone the repository**
```bash
git clone [https://github.com/Harsha-yalamuru/ATTYR_1.git](https://github.com/Harsha-yalamuru/ATTYR_1.git)
cd ATTYR_1
```

**2. Install Dependencies**
Install all required Python packages using the requirements file:
```bash
pip install -r requirements.txt
```

**3. Set up Directory Structure**
The pipeline requires specific folders to process images. Create the following empty directories in your root folder:
* `inputs/` (Place your raw images here)
* `garments/` (The system will output segmented items here)
* `models/` (Required for the model weights)

**4. Download Model Weights**
Because machine learning models are too large for GitHub, you must download the pre-trained `.pth` and `.json` weights manually.
* **Download Link:** [ATTYR Model Weights (Google Drive)](https://drive.google.com/drive/folders/1l2elGtLGUc1jTgT1NM54ur4U5VF5bwNq?usp=sharing)
* **Action:** Download all files from that drive and place them directly inside the `models/` folder you created in Step 3.
* **groundingdino weights:** if not able to download then use this direct download link [groundingdino_swinb_cogcoor.pth](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth)
* **SAM:** [meta SAM](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)

## 🌐 Unified FastAPI Stylist Server

ATTYR_1 has been completely unified into a monolithic Backend API that pairs the raw segmentation pipeline with an advanced **Marqo-FashionCLIP** vector indexer and a localized **Llama 3.2 3B** AI Styling Engine.

### Starting the Server
```bash
python main.py
```

### The API Endpoints
Once the Uvicorn terminal reports `Fashion Stylist Backend Ready`, open your browser to [http://localhost:8080/docs](http://localhost:8080/docs).

* `POST /upload_garments`: Upload any raw image natively through the Swagger UI. The pipeline will automatically extract garments/jewelry, classify them, append them to `closet_1.json`, and rebuild the semantic vectors. 
* `POST /style`: Send a natural English text query (e.g. *"I need a business outfit in Bangalore for a summer evening"*) and the local LLM will utilize the extracted dataset to return a mathematically validated full-body outfit paired with localized weather logic.
