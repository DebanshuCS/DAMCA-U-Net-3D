# DAMCA U-Net (`DAMCAUNet3D`) — Experiment 6 (`DAMCA_UNet_v6`)

## Key Upgrades in `DAMCA_UNet_v6` (Experiment 6)
1. **Full 160-Slice Native Volume (`SAGITTAL_CROP_ENABLE = False`, `WORK_SIZE = (160, 384, 384)`)**:
   - Retains all 160 sagittal slices so off-center lateral and medial cartilage is never clipped.
2. **Razor-Sharp Chondral Preprocessing (`GGF_ENABLE = False`)**:
   - Disables pre-network 3D Gaussian filtering so 2–4 voxel thin cartilage boundaries remain sharp at the subchondral bone and synovial fluid interfaces.
3. **3D Normalized Anatomical Coordinate Channels (`USE_COORD_CHANNELS = True`, `IN_CHANNELS = 4`)**:
   - Feeds `[MRI, z_norm, y_norm, x_norm]` in `[-1, 1]` into the Dual Stem for every training patch and inference sliding window, giving every patch exact 3D anatomical positioning (Lateral `L5` vs. Medial `L4`, Superior Femur `L1` vs. Inferior Tibia `L3`).
4. **Standard Combined Soft Dice + Cross-Entropy Loss ($\mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{CE}}$)**:
   - Standard **nnU-Net / UNETR++** loss with strict 1:1 False-Positive / False-Negative balance at $P = 0.50$, eliminating the 1-voxel false-positive cartilage halo.
5. **End-to-End 6-Channel Residual `CartilageRefinementBranch`**:
   - Keeps gradient flow intact and refines all 6 logit channels together in the same Softmax frame.
6. **True 3D Single-LCC + Hole-Filling Bone Post-Processing & Coordinate-Preserving TTA**:
   - Keeps strictly the single largest 3D connected component (`counts.argmax()`) for Femur (`L1`) and Tibia (`L3`), fills internal 3D bone holes (`binary_fill_holes`), and runs batched GPU sliding-window inference (`SW_BATCH_SIZE = 4`).
7. **Uncropped 1:1 Physical-Aspect Full-FOV Visualizations & Separate Pure Training Timing**:
   - Renders full uncropped Sagittal, Coronal, Axial, and zoomed `Axial (joint crop)` views at exact 1:1 physical millimeter proportions without stretching.
   - Tracks `Pure Training Time` separately from validation and test evaluation time, and computes `HD95 (mm)` on both validation and test splits.

## Server Paths
- **Experiment Root**: `/nas_hcfc/debanshu001/DAMCA_Experiments/experiments/Experiment_6`
- **Dataset Root**: `/nas_hcfc/debanshu001/oai_zib/oai_zib`

## Running on the Server
```bash
cd /nas_hcfc/debanshu001/DAMCA_Experiments/experiments/Experiment_6/DAMCA_UNet_v6
nohup python train.py > training.log 2>&1 & tail -f training.log
```
