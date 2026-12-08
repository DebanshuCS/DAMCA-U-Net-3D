# DAMCA-U-Net-3D

**DAMCA-UNet: Dense Multi-Scale Context Aggregation with Coarse-to-Fine Attention for 3D Knee Segmentation**

This repository contains the official PyTorch implementation, configurations, training logs, evaluation scores, training curves, and test visualizations for **DAMCA-UNet3D** on the OAI-ZIB 3D knee MRI dataset:

- **`Experiment_6/`** — Native-resolution $160 \times 160 \times 80$ patch training (`GGF_ENABLE = False`, `ROI_ENABLE = False`): **91.6% FG DSC**, **85.2% IoU**, **0.91 mm HD95**.
- **`Experiment_6_128_128_64/`** — Fast native-resolution $128 \times 128 \times 64$ patch training (`GGF_ENABLE = False`, `ROI_ENABLE = False`): **91.5% FG DSC**, **85.0% IoU**, **0.91 mm HD95** ($2.18\times$ faster training).
- **`Experiment_7/`** — Native-resolution $128 \times 128 \times 64$ patch training with 3D Gaussian Guided Filtering (`GGF_ENABLE = True`, $\sigma_s = 0.5, r = 1, \epsilon = 0.005$): **91.7% FG DSC**, **85.3% IoU**, **0.89 mm HD95**.

> **Note:** Large `.pth` model checkpoints (`418 MB` each) and raw 3D NIfTI segmentation volumes are excluded from the Git branch via `.gitignore` to stay within GitHub's 100 MB file-size limit.
