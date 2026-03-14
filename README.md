# 🌍 DeepGlobe Land Cover Classification — Deep Learning (v2)

> **Upgrade from:** [Land Cover Classification — ML Version (v1)](https://github.com/choua1b/land_classifier_ml )
> *(Replace the link above with your actual v1 repo URL)*

A full **semantic segmentation** pipeline on the [DeepGlobe Land Cover Dataset](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset) using **DeepLabV3+** with a ResNet-50 backbone — a significant step up from the classical machine learning approach.

---

## 🆚 v1 (ML) → v2 (Deep Learning) Upgrade

| Feature | v1 — Machine Learning | v2 — Deep Learning (This) |
|---|---|---|
| Model | Random Forest / SVM | DeepLabV3+ (ResNet-50/101) |
| Input | Hand-crafted features | Raw RGB pixels (512×512) |
| Augmentation | None | Rich spatial + color augmentations |
| Loss | Cross-entropy | Focal + Dice (Combined) |
| Precision | FP32 | Mixed Precision (AMP) |
| Scheduler | None | OneCycleLR with warm-up |
| Metric | Per-pixel accuracy | Mean IoU + F1 per class |
| Confusion Matrix | ✅ | ✅ + Normalised heatmap |

---

## 🏗️ Architecture Overview

```
Input (3 × 512 × 512)
      │
  ResNet-50 Encoder  ◄── ImageNet pretrained
      │
  ASPP Module  ◄── Multi-scale context (atrous rates: 12, 24, 36)
      │
  DeepLabV3+ Decoder  ◄── Low-level skip connections
      │
Output (7 × 512 × 512) → argmax → Segmentation Map
```

**Parameters:** ~26.7 M (FP32) · **Model size:** ~107 MB

---

## ✅ Key Features

- ✅ **DeepLabV3+** with interchangeable ResNet-50 / ResNet-101 backbone
- ✅ **ASPP Module** — Atrous Spatial Pyramid Pooling for multi-scale context
- ✅ **Rich Augmentation** — geometric, color, noise, and cutout (Albumentations)
- ✅ **Mixed Precision Training** — PyTorch AMP (faster training, lower VRAM)
- ✅ **Combined Loss** — Focal Loss + Dice Loss
- ✅ **OneCycleLR Scheduler** with cosine annealing warm-up
- ✅ **Early Stopping** with configurable patience
- ✅ **Resume Training** from any checkpoint
- ✅ **Test-Time Augmentation (TTA)** toggle
- ✅ **EDA plots** — sample grid & class pixel distribution
- ✅ **Per-class IoU & F1** evaluation table
- ✅ **Normalised Confusion Matrix** heatmap
- ✅ **Prediction Visualization** — image / ground truth / prediction side-by-side

---

## 🗺️ Land Cover Classes

| # | Class | Color |
|---|---|---|
| 0 | Urban Land | 🟦 Cyan `(0, 255, 255)` |
| 1 | Agriculture Land | 🟨 Yellow `(255, 255, 0)` |
| 2 | Rangeland | 🟪 Magenta `(255, 0, 255)` |
| 3 | Forest Land | 🟩 Green `(0, 255, 0)` |
| 4 | Water | 🔵 Blue `(0, 0, 255)` |
| 5 | Barren Land | ⬜ White `(255, 255, 255)` |
| 6 | Unknown | ⬛ Black `(0, 0, 0)` |

---

## 📁 Repository Structure

```
land-cover-classification-dl/
│
├── land_classifier_dl.ipynb   # Main notebook (Kaggle-ready)
├── README.md
└── .gitignore
```

---

## 🚀 Getting Started

### Option A — Run on Kaggle (Recommended)

1. Go to [Kaggle](https://www.kaggle.com) and create a new notebook.
2. Add the dataset: **Add Data → Search "deepglobe" → deepglobe-land-cover-classification-dataset**.
3. Enable GPU: **Settings → Accelerator → GPU T4 x2** (or P100).
4. Upload `land_classifier_dl.ipynb` and run all cells.

### Option B — Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/land-cover-classification-dl.git
cd land-cover-classification-dl

# 2. Install dependencies
pip install torch torchvision albumentations segmentation-models-pytorch \
            opencv-python scikit-learn pandas matplotlib seaborn tqdm

# 3. Download the dataset from Kaggle and update the path in Config:
#    INPUT_DIR = '/path/to/deepglobe-land-cover-classification-dataset'

# 4. Launch Jupyter
jupyter notebook land_classifier_dl.ipynb
```

---

## ⚙️ Configuration

All hyperparameters live in the `Config` class (Section 2):

```python
class Config:
    ENCODER         = 'resnet50'  
    BATCH_SIZE      = 24
    EPOCHS          = 100
    LEARNING_RATE   = 3e-4
    MAX_LR          = 1e-3
    FOCAL_WEIGHT    = 1.0
    DICE_WEIGHT     = 1.0
    PATIENCE        = 10           # Early stopping patience
    USE_TTA         = False        # Test-Time Augmentation
    RESUME          = False        # Resume from checkpoint
```

---

## 📊 Results

> Results from training on Kaggle with Tesla T4 GPU, 100 epochs.

| Metric | Score |
|---|---|
| **Mean IoU** | 65.73 |
| **Mean F1** | 89.64 |
| **Pixel Accuracy** | 94.56|

### Per-Class IoU

| Class | IoU | F1 |
|---|---|---|
| Urban Land | — | — |
| Agriculture Land | — | — |
| Rangeland | — | — |
| Forest Land | — | — |
| Water | — | — |
| Barren Land | — | — |
| Unknown | — | — |

---

## 🖼️ Outputs

After training, the following files are saved to `/kaggle/working/`:

| File | Description |
|---|---|
| `checkpoints/best_model.pth` | Best model checkpoint (resumable) |
| `deeplabv3plus_weights.pth` | Model weights only |
| `metrics.csv` | Per-class IoU & F1 |
| `training_history.png` | Loss / IoU / F1 / Accuracy / LR / Gap plots |
| `confusion_matrix.png` | Normalised confusion matrix heatmap |
| `predictions.png` | Qualitative prediction examples |
| `eda_samples.png` | Sample satellite images + masks |
| `eda_class_dist.png` | Class pixel distribution bar chart |
| `history.pkl` | Full training history (Python dict) |

---

## 📧 Contact

For questions or feedback, please open an issue on GitHub or contact "chouaibjbel6@gmail.com"

---

## 🔗 Related

- 📦 **v1 — ML Version:** [land-cover-classification-ml](https://github.com/choua1b/land_classifier_ml)
- 📊 **Dataset:** [DeepGlobe Land Cover Classification](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset)
- 📄 **Paper:** [DeepGlobe 2018: A Challenge to Parse the Earth through Satellite Images](http://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w4/Demir_DeepGlobe_2018_A_CVPR_2018_paper.pdf)

---

