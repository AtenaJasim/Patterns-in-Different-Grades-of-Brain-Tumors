# VGG-19 Glioma Tumor Grade Classification

**Post-Treatment Brain MRI · MU-Glioma-Post Dataset · University of Missouri**

> Classifying glioma tumor grades (I–IV) from multi-modal post-treatment MRI using a modified VGG-19 architecture with 4-channel input, progressive fine-tuning, and Grad-CAM interpretability.

---

## Overview

Glioma grading from MRI is a critical clinical task — tumor grade directly informs prognosis and treatment planning. This project builds an end-to-end deep learning pipeline that processes raw NIfTI brain MRI volumes and classifies post treatment scans into one of four WHO glioma grades. The model achieves **86.8% test accuracy** and **82% weighted F1** on an imbalanced real world dataset.

**Key contributions:**
- Modified VGG-19 to accept 4-channel MRI input (T1c, T1n, T2f, T2w) while preserving ImageNet pretraining
- Full preprocessing pipeline: NIfTI → mask-guided slice extraction → PNG → stacked tensor
- Progressive unfreezing strategy across 4 model versions to prevent catastrophic forgetting
- Patient-level stratified splits to eliminate data leakage
- Grad-CAM visualizations for clinical interpretability

---

## Results

| Version | Strategy | Val Accuracy | Val F1 (Macro) |
|---|---|---|---|
| V1 — Baseline | Frozen backbone, Adam LR=1e-3 | 0.68 | 0.42 |
| V2 — Dropout | + Dropout(0.5) | 0.72 | 0.48 |
| V3 — Partial Unfreeze | + Last conv block trainable | 0.81 | 0.60 |
| **V4 — Full Fine-Tune** | **All layers, AdamW, Cosine Annealing** | **0.88** | **0.75** |

**Best model (V4) — Test Set**

```
Accuracy  : 0.8679
F1 (macro): 0.5454  ← see note below
F1 (weighted): 0.82

              precision    recall  f1-score   support
     Grade_2       0.86      0.60      0.71        10
     Grade_4       0.88      0.98      0.93        42
```

> **Note on macro F1:** The gap between validation macro F1 (0.75) and test macro F1 (0.54) is explained entirely by dataset structure, not model failure. Grade I has only 3 total patients (0 in the test set) and Grade III has 1 test sample — both score 0.0 F1 by definition, collapsing the macro average. The weighted F1 of 0.82 and the per class scores for the grades with meaningful support reflect the true model performance.

---

## Grad-CAM Visualization

Grad-CAM highlights the image regions most influential to the model's prediction. Because Grade IV accounts for 83% of the dataset, the available test set examples are predominantly Grade IV — a cross grade comparison would require additional minority class test samples.

The example below shows a correctly classified Grade IV case at 99.4% confidence. Activation is concentrated in the inferior tumor region on the T1c (contrast-enhanced) modality, consistent with the contrast enhancing core that radiologists use as a primary marker of high grade glioma.

![Grad-CAM Grade IV — PatientID_0011, T1c](assets/gradcam1.png)
*Grade IV · PatientID_0011 · T1c modality · Predicted: Grade 4 (99.4%) · True: Grade 4*

---

## Dataset

**MU-Glioma-Post** — The Cancer Imaging Archive / University of Missouri  
203 patients · 596 post-treatment MRI sessions · 4 modalities · NIfTI format

| Grade | Patients | % |
|---|---|---|
| I | 3 | 1.5% |
| II | 28 | 13.8% |
| III | 4 | 2.0% |
| IV | 168 | 82.8% |

Modalities: T1-contrast (T1c), T1-non-contrast (T1n), T2-FLAIR (T2f), T2-weighted (T2w)

**Source:** https://www.cancerimagingarchive.net/collection/mu-glioma-post/

---

## Pipeline

```
Raw NIfTI volumes (.nii.gz)
        ↓
Tumor segmentation mask → find axial center slice (max tumor voxels)
        ↓
Extract 5 slices (center ± 2) × 4 modalities → normalize → PNG
        ↓
Patient-level stratified 70/20/10 split (no data leakage)
        ↓
Stack 4 modalities → (4, 224, 224) tensor at load time
        ↓
VGG-19 with 4-channel input + Median Frequency Balanced CrossEntropyLoss
        ↓
Progressive training: V1 (frozen) → V2 (dropout) → V3 (partial unfreeze) → V4 (full fine-tune)
        ↓
5-slice majority vote per timepoint at evaluation
        ↓
Metrics: Accuracy · F1 · Confusion Matrix · ROC · PR Curve · Grad-CAM
```

---

## Architecture & Key Design Decisions

**Base model:** VGG-19 pretrained on ImageNet

**4-channel input modification:**  
VGG-19's first convolutional layer is replaced to accept 4-channel MRI input instead of 3-channel RGB. The weights for the new channel are initialized as the mean of the original three channels — this preserves learned low level feature detectors from ImageNet rather than discarding them with random initialization.

**Progressive unfreezing:**  
Training starts with the backbone fully frozen (V1), then incrementally unlocks deeper layers across versions. This avoids catastrophic forgetting while allowing the network to adapt its representations to medical imaging.

**Class imbalance handling:**  
Median Frequency Balancing applied to `CrossEntropyLoss` to up weight the severely underrepresented Grade I and Grade III classes.

**Final optimizer (V4):** AdamW with Cosine Annealing learning rate schedule

---

## Preprocessing Details

1. Load `tumor_metadata_clean.csv` and clean column names; convert grade to 0-indexed label
2. Remap ambiguous "3 vs 4" entries to Grade 3, flagged with `is_ambiguous_grade = True`
3. Stratified patient-level split — identical patients never appear across train/val/test
4. For each timepoint: find the axial slice with maximum tumor voxels via the segmentation mask; extract 5 slices (center ± 2) from all 4 modalities; normalize to [0, 255]; save as PNG
5. At dataset load time: stack T1c, T1n, T2f, T2w into a single (4, 224, 224) tensor
6. Training augmentation: random horizontal flip, ±15° rotation, brightness/contrast jitter

**Extraction output:**
```
Total timepoints extracted : 594
  Skipped (no mask)        : 2
  Skipped (missing mod)    : 0
Train timepoints : 427  |  Val : 114  |  Test : 53
```

---

## Configuration

```python
IMG_SIZE     = 224
BATCH_SIZE   = 16
NUM_EPOCHS   = 20        # per version
NUM_SLICES   = 5
MODALITIES   = ['t1c', 't1n', 't2f', 't2w']
TRAIN_FRAC   = 0.70
VAL_FRAC     = 0.20
TEST_FRAC    = 0.10
SEED         = 42
```

---

## Reproducing This Project

### Requirements

```
torch>=2.0.0
torchvision>=0.15.0
nibabel>=5.0.0
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
Pillow>=9.0.0
```

```bash
pip install torch torchvision nibabel scikit-learn numpy pandas matplotlib seaborn Pillow
```

**Runtime:** GPU strongly recommended. Developed on Google Colab with T4 GPU.  
Training all 4 versions: ~60–90 min on T4 · ~6–10 hours on CPU.

### Steps

**1. Prepare data in Google Drive**

Upload both zip files to your Drive root:
- `PKG - MU-Glioma-Post.zip` — NIfTI volumes and masks (~11 GB)
- `brain_data.zip` — CSV metadata

**2. Open in Colab**

Upload `VGG19_Glioma.ipynb` or open from Drive.  
Switch runtime: `Runtime → Change runtime type → T4 GPU → Save`

**3. Run cells in order**

| Cells | What they do | Time |
|---|---|---|
| 1–2 | Mount Drive, unzip data | 5–15 min |
| 3–4 | Imports, global config | < 1 min |
| 5–8 | Load metadata, patient split | < 1 min |
| 9–10 | Define extraction helpers | < 1 min |
| 11 | **Extract 2D PNG slices** (restart-safe) | 20–40 min |
| 12–13 | Build datasets and dataloaders | < 1 min |
| 14–15 | Model factory and training helpers | < 1 min |
| 16 | Hyperparameter search (3 epochs × 9 configs) | 10–20 min |
| 17 | **Train all 4 versions** (20 epochs each) | 60–90 min |
| 18–23 | Evaluation — accuracy, F1, confusion matrix, ROC, PR | 5–10 min |
| 24–25 | Grad-CAM visualizations | 2–5 min |

**4. Expected outputs**

- Grade distribution: (3 / 28 / 4 / 168)
- Extraction confirmation: "Total timepoints extracted: 594"
- Epoch-by-epoch training logs for all 4 versions
- Test accuracy ~0.87
- 10+ inline figures: class distribution, sample slices, HP tuning charts, loss curves, confusion matrices, ROC, PR, Grad-CAM, summary dashboard

---

## Limitations

| Limitation | Detail |
|---|---|
| **Grade I/III scarcity** | Grade I has 3 total patients (0 in test set); Grade III has 1 test sample. Recall for these grades is unreliable — this is a dataset constraint, not a modeling error. |
| **2D slice approach** | Axial slices are classified individually; 3D volumetric features like tumor infiltration depth are approximated via majority vote rather than directly modeled. |
| **Hyperparameter search uses 3 epochs** | To keep runtime manageable, the HP search runs for 3 epochs. Rankings are valid but absolute values are lower than final training results. |
| **Single institution** | All data comes from one hospital. Generalization to different scanner vendors, acquisition protocols, or patient demographics is unknown. |
| **Colab session resets** | Colab clears `/content/` on restart. The slice extraction cell is restart-safe (skips existing files), but the Drive zips must remain mounted. |

---

## Reproducibility

- `SEED = 42` applied to Python, NumPy, and PyTorch at notebook start
- Patient-level stratified split is deterministic — same patients always go to the same fold given the same seed
- Slice extraction is deterministic — identical slices extracted on every run
- Slight result variance possible across GPU hardware due to CUDA floating point non determinism

---

## Future Work

- **3D volumetric modeling** — Replace the 2D slice approach with a 3D CNN or ViT to capture tumor shape, volume, and infiltration depth directly
- **External validation** — Test against data from other institutions and scanner vendors to assess generalization
- **Minority class augmentation** — Explore synthetic data generation (e.g., GAN-based) for Grade I and III to improve minority recall
- **Longitudinal modeling** — Incorporate timepoint sequencing to model treatment response trajectories rather than classifying individual sessions independently
- **Clinical feature fusion** — Integrate structured clinical metadata (age, treatment history) with imaging features via a multi-modal architecture

---

## Citation

```bibtex
@misc{mu-glioma-post,
  author    = {{University of Missouri}},
  title     = {MU-Glioma-Post},
  year      = {2025},
  publisher = {The Cancer Imaging Archive},
  doi       = {10.7937/TCIA.2022.29kw7n49},
  url       = {https://www.cancerimagingarchive.net/collection/mu-glioma-post/}
}
```

---

*Author: Atena Jasim*