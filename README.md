# 📄 README.md (English)

```markdown
# Kinship Recognition System

## Robust Kinship Recognition in Harsh Image Conditions using Deep Learning

A deep learning-based system for kinship verification from facial images, designed to perform reliably under challenging real-world conditions such as blur, noise, low light, glasses, masks, and JPEG compression.

---

## 📌 Overview

This project implements an end-to-end kinship recognition system that takes two facial images as input and determines whether they share a first-degree kinship relationship. The system is built to be robust against various image quality degradations that commonly occur in real-world scenarios.

### Five Classes:
- No Relation
- Father - Son
- Father - Daughter
- Mother - Son
- Mother - Daughter

---

## 🧠 Model Architecture

The model consists of three main components:

1. **Feature Extractor**: InceptionResnetV1 pre-trained on VGGFace2 (3M facial images)
2. **Fusion Layer**: Combines two feature vectors using concatenation, absolute difference, and element-wise product → 2048-dim output
3. **Classification Head**: Linear layers with BatchNorm, GELU, Dropout (0.5), and Residual Blocks → 5-class output

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **~72%** |
| **ROC AUC (Macro)** | **0.949** |
| **Precision (Macro)** | 0.673 |
| **Recall (Macro)** | 0.773 |
| **F1-Score (Macro)** | 0.706 |

### Per-Class Performance (with TTA)

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| No Relation | 0.90 | 0.61 | 0.73 |
| Father - Son | 0.61 | 0.82 | 0.70 |
| Father - Daughter | 0.70 | 0.88 | 0.75 |
| Mother - Son | 0.75 | 0.84 | 0.71 |
| Mother - Daughter | 0.69 | 0.62 | 0.66 |

---

## 🗂️ Project Structure

```
kinship_project/
├── config.py                 # Configuration settings
├── model.py                  # Model architecture
├── data_loader.py            # Dataset loading & preprocessing
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
├── inference.py              # Single prediction script
├── app.py                    # Gradio web interface
├── robust_augmentation.py    # Custom augmentations
├── generate_augmented_dataset.py  # Offline augmentation generator
├── utils.py                  # Helper functions
├── checkpoints/              # Saved model checkpoints
├── logs/                     # Training logs & plots
└── requirements.txt          # Dependencies
```

---

## ⚙️ Requirements

```bash
pip install torch torchvision facenet-pytorch numpy pillow matplotlib seaborn scikit-learn gradio tqdm scipy
```

---

## 🚀 Usage

### 1. Training
```bash
python train.py --mode train
```

### 2. Fine-Tuning
```bash
python train.py --mode finetune
```

### 3. Evaluation
```bash
python evaluate.py --checkpoint ./checkpoints/best_model.pth
```

### 4. Web Interface
```bash
python app.py
```

### 5. Single Inference
```bash
python inference.py --img1 parent.jpg --img2 child.jpg
```

---

## 📦 Dataset

- **KinFaceW-I** (533 image pairs)
- **KinFaceW-II** (1,000 image pairs)
- **Augmented versions**: 10 copies per image with 21 types of augmentations

---

## 💡 Key Features

- ✅ **7 types of harsh conditions**: Blur, noise, low light, flash, glasses, mask, JPEG compression
- ✅ **Dual augmentation strategy**: Offline (disk) + Online (in-training)
- ✅ **Curriculum Learning**: 3-phase training (freeze → partial unfreeze → full unfreeze)
- ✅ **Fine-tuning** with low learning rate (1e-5)
- ✅ **TTA** (Test-Time Augmentation) support
- ✅ **Gradio web interface** with quality warnings

---

## 📁 Checkpoints

| File | Description |
|------|-------------|
| `best_model.pth` | Final model (Epoch 25, Val Acc: 72.17%) |
| `best_model_finetuned.pth` | Fine-tuned model (Epoch 2, Val Acc: 76.74%) |

---

## 📜 License

MIT License - Free for academic and commercial use.

---

## 👨‍💻 Author

**Mohammad Mahdi Yeganeh**  
University of National Skills, Shahid Mohsen Mohajer Isfahan Branch  
Thesis Advisor: Professor Mohammad Reza Mojtabaei

---

## 🙏 Acknowledgments

- VGGFace2 dataset for pre-training
- KinFaceW dataset for kinship verification
- PyTorch community for open-source tools

---



🌹
