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

