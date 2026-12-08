# DAMCA-U-Net-3D

**DAMCA-UNet: Dense Multi-Scale Context Aggregation with Coarse-to-Fine Attention for 3D Knee Segmentation**

This repository provides the official PyTorch implementation, configuration files, training logs, evaluation scores, training curves, and test visualizations for **DAMCA-UNet3D** on the **OAI-ZIB** 3D knee MRI dataset.

---

## 1. Repository Structure & Benchmark Results

| Directory | Patch Size | Preprocessing | FG DSC (%) | Mean IoU (%) | 3D HD95 (mm) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`Experiment_6/`** | $160 \times 160 \times 80$ | Native resolution, `[0.5, 99.5]` clip + Z-score (`GGF=False`, `ROI=False`) | **91.6** | **85.2** | **0.91** |
| **`Experiment_6_128_128_64/`** | $128 \times 128 \times 64$ | Native resolution, `[0.5, 99.5]` clip + Z-score (`GGF=False`, `ROI=False`) | **91.5** | **85.0** | **0.91** |
| **`Experiment_7/`** | $128 \times 128 \times 64$ | Native resolution, `[0.5, 99.5]` clip + Z-score + 3D GGF ($\sigma_s=0.5, r=1, \epsilon=0.005$) | **91.7** | **85.3** | **0.89** |

Each experiment directory contains:
- `DAMCA_UNet_v6/` (or `DAMCA_UNet_v7/`): Full modular PyTorch source code (`configs/`, `data/`, `models/`, `losses/`, `scripts/`, `utils/`, `train.py`, `requirements.txt`).
- `outputs/scores/`: Per-subject `test_scores.csv`, `val_scores.csv`, `test_summary_*.txt`, and `execution_timing.txt`.
- `outputs/training_curves/` & `outputs/test_metrics/`: Training/validation curves and test metric summaries.
- `outputs/test_visualizations/`: Multi-planar (sagittal, coronal, axial, and zoomed joint) qualitative overlays.

> **Note:** Large `.pth` model checkpoints (`418 MB` each) and raw 3D NIfTI segmentation masks are excluded from the Git branch via `.gitignore` to comply with GitHub's 100 MB file-size limit.

---

## 2. Dataset Download Instructions (OAI-ZIB)

All experiments are conducted on the publicly available **Osteoarthritis Initiative – Zuse Institute Berlin (OAI-ZIB)** 3D knee MRI dataset:

- **Official Repository:** https://gitlab.com/groups/vvr/OActive/osteoarthritis_initiative_zib_dataset
- **Imaging Sequence:** 3T Siemens Trio, sagittal 3D Double-Echo Steady-State (DESS)
- **Native Volume Dimensions:** $384 \times 384 \times 160$ voxels (NIfTI `.nii.gz`)
- **Native Voxel Spacing:** $0.365 \times 0.365 \times 0.70\text{ mm}$ (in-plane $\times$ through-plane)
- **Anatomical Label Classes ($C = 6$):**
  - `0`: Background
  - `1`: Femur
  - `2`: Femoral Cartilage
  - `3`: Tibia
  - `4`: Medial Tibial Cartilage
  - `5`: Lateral Tibial Cartilage

### Expected Directory Layout
After downloading and extracting the NIfTI volumes and expert label maps, organize them as follows:

```text
/path/to/oai_zib/
├── train_MRI/          # Training/validation 3D DESS MRI volumes (*.nii.gz)
├── train_labelmaps/    # Corresponding 6-class ground-truth masks (*.nii.gz)
├── test_MRI/           # Held-out test 3D DESS MRI volumes (*.nii.gz)
└── test_labelmaps/     # Held-out test ground-truth masks (*.nii.gz)
```

Point the pipeline to your local dataset directory by setting the `OAI_ZIB_ROOT` environment variable before running `train.py`:

```bash
export OAI_ZIB_ROOT="/path/to/oai_zib"
```

---

## 3. Data Preprocessing Protocol

To preserve sub-millimeter osteochondral boundary fidelity across thin $2\text{--}4$ voxel articular cartilage layers:

1. **Native-Resolution Preservation (No Downsampling / No Hard ROI Cropping):**
   - Volumes are kept at their full native $384 \times 384 \times 160$ resolution (`ROI_ENABLE = False`, `SAGITTAL_CROP_ENABLE = False`) without slicing into 2D JPEG images or pruning outer sagittal slices.
2. **Percentile Intensity Clipping:**
   - Raw voxel intensities $I$ are clipped per volume to the $[0.5, 99.5]$ percentile range to suppress outlier scanner spikes while preserving native contrast gradients:
     $$I_{\text{clip}} = \min(\max(I, P_{0.5}), P_{99.5})$$
3. **Whole-Volume Z-Score Normalization:**
   - Each clipped volume is standardized independently to zero mean and unit variance:
     $$I_{\text{norm}} = \frac{I_{\text{clip}} - \mu}{\sigma + 10^{-8}}$$
4. **Pre-Network Filtering (`Experiment_6` vs. `Experiment_7`):**
   - `Experiment_6` & `Experiment_6_128_128_64`: `GGF_ENABLE = False` (no pre-network spatial smoothing).
   - `Experiment_7`: `GGF_ENABLE = True` (3D edge-preserving Gaussian Guided Filter with $\sigma_s = 0.5$, $r = 1$, $\epsilon = 0.005$).
5. **Geometry-Preserving Intensity Augmentations (Training Only):**
   - Spatial flipping, elastic deformation, and random zooming are omitted to preserve true anatomical orientation and chondral thickness.
   - Intensity-only augmentations are applied: gamma contrast ($\gamma \in [0.85, 1.20]$), intensity scaling ($[0.90, 1.10]$), brightness shift ($[-0.08, 0.08]$), and additive Gaussian noise ($\sigma \in [0.005, 0.02]$).

All preprocessing logic is implemented in `data/preprocessing.py` and `data/dataset.py`.

---

## 4. Data Splitting & Reproducibility Protocol

- **Patient-Wise Splitting:** Scans are partitioned strictly at the **patient/subject level** so that no subject appears in more than one split (zero data leakage between training, validation, and test sets).
- **Deterministic Seeding:** All splits, patch sampling, weight initialization, and DataLoader workers are seeded with `SEED = 42` in `configs/config.py`.
- **Patch Extraction & Sliding-Window Inference:**
  - **Training:** Native-resolution 3D patches ($128 \times 128 \times 64$ or $160 \times 160 \times 80$) are extracted directly from the full $384 \times 384 \times 160$ scan.
  - **Inference:** Full-volume sliding-window inference with $50\%$ overlap and 3D Gaussian weighting ($\sigma = 0.125\,p$), followed by 3D largest connected component (LCC) bone cleanup, hole filling, and bone-proximity cartilage filtering.

---

## 5. Installation & Usage

```bash
# 1. Install dependencies
cd Experiment_6_128_128_64/DAMCA_UNet_v6
pip install -r requirements.txt

# 2. Set dataset path
export OAI_ZIB_ROOT="/path/to/oai_zib"

# 3. Train & evaluate DAMCA-UNet3D
python train.py
```

All hyperparameters (learning rate `2e-4`, AdamW, 6-epoch warm-up + cosine annealing, 200 epochs, `fp16` mixed precision, and 5-head deep supervision weights `(1.0, 0.40, 0.20, 0.10, 0.05)`) are configured in `configs/config.py`.
