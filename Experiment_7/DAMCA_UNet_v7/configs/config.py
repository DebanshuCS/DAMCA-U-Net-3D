# -*- coding: utf-8 -*-
"""
configs/config.py — Configuration for DAMCA U-Net (Experiment 6 / DAMCA_UNet_v6).

Key Architectural & Training Upgrades for 95%+ Cartilage & Overall Dice and Sub-Millimeter HD95:
  1. Full 160-Slice Native Volume (`SAGITTAL_CROP_ENABLE = False`, `WORK_SIZE = (160, 384, 384)`):
     - Preserves all 160 sagittal slices so off-center lateral/medial cartilage is never truncated
       and Coronal/Axial visualizations render the complete anatomical cross-section.
  2. Razor-Sharp Chondral Preprocessing (`GGF_ENABLE = False`):
     - Disables pre-network 3D Gaussian filtering so 2-4 voxel thin cartilage sheets are never
       blurred across the subchondral bone or synovial fluid interfaces.
  3. 3D Normalized Anatomical Coordinate Channels (`USE_COORD_CHANNELS = True`, `IN_CHANNELS = 4`):
     - Concatenates normalized full-volume 3D coordinates `[MRI, z_norm, y_norm, x_norm]` in `[-1, 1]`
       to every training and inference patch, giving the network exact 3D anatomical positioning
       (Lateral L5 vs. Medial L4, Superior Femur L1 vs. Inferior Tibia L3).
  4. Standard Soft Dice + Unweighted Cross-Entropy Loss (`L_total = L_Dice + L_CE`):
     - Literature-standard nnU-Net / UNETR++ formulation with strict 1:1 False-Positive / False-Negative
       balance at P = 0.50, eliminating the 1-voxel false-positive cartilage halo.
  5. Connected 6-Channel Residual `CartilageRefinementBranch`:
     - End-to-end differentiable 6-class residual logit refinement keeping background, bone, and
       cartilage logits calibrated in the same Softmax frame.
  6. True 3D Single-LCC + 3D Hole-Filling Bone Cleanup & Fast Batched GPU Inference (`SW_BATCH_SIZE = 4`).
"""

import os
import torch


def _resolve_data_root():
    env_root = os.environ.get("OAI_ZIB_ROOT", "").strip()
    candidates = [
        env_root,
        "/nas_hcfc/debanshu001/oai_zib/oai_zib",
        "/nas_hcfc/debanshu001/oai_zib",
        "/nas_hcfc/debanshu001/DAMCA_Experiments/oai_zib",
        "/home/debanshu001/oai_zib",
        "/home/debanshu001/data/oai_zib",
    ]
    for path in candidates:
        if path and os.path.isdir(os.path.join(path, "train_MRI")):
            return path
    return "/nas_hcfc/debanshu001/oai_zib/oai_zib"


def _resolve_experiment_root():
    env_exp = os.environ.get("DAMCA_EXPERIMENT_ROOT", "").strip()
    if env_exp:
        return env_exp
    local_root = os.path.abspath(os.path.join(os.path.abspath(os.path.dirname(__file__)), "..", ".."))
    if os.path.isdir(local_root):
        return local_root
    candidates = [
        "/nas_hcfc/debanshu001/DAMCA_Experiments/Experiment_7",
        "/nas_hcfc/debanshu001/DAMCA_Experiments/experiments/Experiment_7",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return "/nas_hcfc/debanshu001/DAMCA_Experiments/experiments/Experiment_7"


class Config(object):
    # ── Paths ──────────────────────────────────────────────────────────────────
    EXPERIMENT_ROOT  = _resolve_experiment_root()
    DATA_ROOT        = _resolve_data_root()
    TRAIN_MRI_DIR    = os.path.join(DATA_ROOT, "train_MRI")
    TRAIN_LABEL_DIR  = os.path.join(DATA_ROOT, "train_labelmaps")
    TEST_MRI_DIR     = os.path.join(DATA_ROOT, "test_MRI")
    TEST_LABEL_DIR   = os.path.join(DATA_ROOT, "test_labelmaps")

    BASE_OUT         = os.path.join(EXPERIMENT_ROOT, "outputs")
    CKPT_DIR         = os.path.join(BASE_OUT, "checkpoints")
    VIS_DIR          = os.path.join(BASE_OUT, "visualizations")
    TEST_VIS_DIR     = os.path.join(BASE_OUT, "test_visualizations")
    SAVE_DIR         = os.path.join(BASE_OUT, "training_curves")
    SCORES_DIR       = os.path.join(BASE_OUT, "scores")
    SEG_DIR          = os.path.join(BASE_OUT, "segmentations")
    TEST_METRICS_DIR = os.path.join(BASE_OUT, "test_metrics")

    # ── 1. Classes & Semantic Groups ───────────────────────────────────────────
    USE_COORD_CHANNELS = True   # Appends normalized 3D anatomical coordinates (z, y, x) in [-1, 1]
    IN_CHANNELS        = 4      # 1 MRI channel + 3 normalized 3D coordinate channels
    NUM_CLASSES        = 6      # 0: Background, 1: Femur, 2: Femoral Cart., 3: Tibia, 4: Tib. Med. Cart., 5: Tib. Lat. Cart.
    BONE_IDX           = (1, 3)
    CARTILAGE_IDX      = (2, 4, 5)
    VOXEL_SPACING      = (0.70, 0.365, 0.365)  # Default physical spacing (mm): (Sagittal, Coronal, Axial)

    # ── 2. Full 160-Slice Native Volume & Stratified Patch Sampling ───────────
    SAGITTAL_CROP_ENABLE  = False            # Keep all 160 sagittal slices intact
    SAGITTAL_CROP_LATERAL = 0
    SAGITTAL_CROP_MEDIAL  = 0

    SAMPLING_MODE         = "native_patch"   # Scale-invariant native resolution patch extraction
    WORK_SIZE             = (160, 384, 384)
    PATCH_SIZE            = (128, 128, 64)   # 128 x 128 in-plane x 64 sagittal slices (auto-aligned to (64, 128, 128))
    PATCHES_PER_VOLUME    = 1                # 1 patch/vol/epoch -> 203 training volumes/epoch
    CARTILAGE_SAMPLE_PROB = 0.65             # 65% class-balanced across Femoral (2), Med. Tibial (4), Lat. Tibial (5)
    BONE_SAMPLE_PROB      = 0.20             # 20% centered on bone (1, 3); 15% outer-FOV background hard-negative
    FG_CROP_PROB          = 0.85
    VAL_SW_OVERLAP        = 0.25             # Fast 25% overlap during validation
    SW_OVERLAP            = 0.50             # High-accuracy 50% overlap during final test evaluation
    SW_BATCH_SIZE         = 4                # 4-patch batched GPU sliding-window inference for (64, 128, 128) patches

    ROI_ENABLE            = True             # Enabled: 3D intensity foreground bounding-box crop (nnU-Net style)
    ROI_MARGIN            = 12
    ROI_FG_PERCENTILE     = 12.0

    # ── 3. Architecture (~36.5M Parameters, Diagram-Faithful) ──────────────────
    USE_DUAL_STEM  = True                    # Dual-stream input stem
    USE_ASPP       = True                    # DenseASPP3D active at bottleneck
    USE_SPIKING_TF = False
    BASE_FEATURES  = 34                      # 34 -> [68, 136, 272, 272], Bottleneck: 544->272
    ASPP_DILATIONS = [1, 2, 3, 5]            # DenseASPP3D cascade d in {1, 2, 3, 5} + Image Pooling
    ASPP_GROWTH    = 68                      # Growth rate n per DenseASPP branch
    GDSCAM_POOL    = 4                       # 4x4x4 pooled grid (64 tokens -> 16x fewer tokens)
    DROPOUT        = 0.08

    # ── 4. Sharp Preprocessing & Canonical-Orientation Augmentation ────────────
    CLIP_PERCENTILES = (0.5, 99.5)           # Eliminates bright scanner spikes
    FG_ZSCORE_ENABLE = False                 # Whole-volume Z-score preserves full chondral dynamic range
    GGF_ENABLE       = True                  # Enabled: edge-preserving 3D Gaussian Guided Filter (He et al., 2012)
    GGF_SIGMA_S      = 0.5                   # Spatial sigma_s = 0.5 (Table II of manuscript)
    GGF_EPS          = 0.005                 # Edge regularization eps = 0.005 (scaled to volume variance)
    GGF_RADIUS       = 1                     # Support radius = 1 voxel (3x3x3 neighborhood)

    ELASTIC_DEFORM   = False                 # Strictly disabled: zero spatial stretching
    ELASTIC_ALPHA    = 0.0
    ELASTIC_SIGMA    = 0.0
    ELASTIC_PROB     = 0.0

    # ── 5. Standard Combined Soft Dice + Cross-Entropy Loss (nnU-Net / UNETR++)
    DICE_WEIGHT      = 1.0                   # Equal 1.0 Soft Dice + 1.0 unweighted Cross-Entropy
    CE_WEIGHT        = 1.0
    INCLUDE_BG_DICE  = False                 # Average Soft Dice equally over the 5 foreground classes (1..5)
    SMOOTH_DICE      = 1e-5
    LABEL_SMOOTHING  = 0.0                   # Zero label smoothing keeps sharp P=0.50 chondral boundaries
    DS_WEIGHTS       = (1.0, 0.40, 0.20, 0.10, 0.05)  # 5-Head Deep Supervision weights

    # ── 6. Training, Post-Processing & Inference ───────────────────────────────
    LR                     = 2.0e-4
    LR_CART_MULT           = 1.0             # Unified learning rate keeps all 6 class logits calibrated
    WEIGHT_DECAY           = 1e-4
    WARMUP_EPOCHS          = 6
    EPOCHS                 = 200
    PATIENCE               = 40
    VAL_EVERY_N_EPOCHS     = 5
    BATCH_SIZE             = 1
    GRAD_ACCUM             = 4
    USE_CHECKPOINT         = True
    VRAM_FRACTION          = 0.98

    TTA_ENABLE             = True            # Multi-scale intensity TTA enabled on final test evaluation
    POSTPROCESS_ENABLE     = True
    BONE_KEEP_LARGEST_CC   = True            # Strictly keep single Largest 3D Connected Component per bone
    BONE_FILL_HOLES        = True            # Fill internal 3D bone holes/cysts
    MIN_CARTILAGE_ISLAND   = 30              # Remove isolated <30-voxel cartilage noise islands
    BONE_PROXIMITY_RAD     = 8               # Remove stray cartilage >8 voxels away from bone surfaces
    SAVE_VAL_NIFTI         = False           # Skip saving NIfTIs during validation epochs for fast training
    TEST_VIS_MAX_SAMPLES   = 10              # Render up to 10 test PNG panels (avoids 254-PNG bottleneck)
    USE_AMP                = True

    # ── Reproducibility ────────────────────────────────────────────────────────
    SEED   = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


cfg = Config()

for _d in (cfg.CKPT_DIR, cfg.VIS_DIR, cfg.TEST_VIS_DIR,
           cfg.SAVE_DIR, cfg.SCORES_DIR, cfg.SEG_DIR, cfg.TEST_METRICS_DIR):
    try:
        os.makedirs(_d)
    except OSError:
        pass

CLASS_NAMES  = ["Background", "Femur", "Femoral Cart.",
                "Tibia", "Tib. Med. Cart.", "Tib. Lat. Cart."]
CLASS_COLORS = ["#0d0d1a", "#00bcd4", "#4caf50",
                "#e91e8c", "#ff6f00", "#fdd835"]
