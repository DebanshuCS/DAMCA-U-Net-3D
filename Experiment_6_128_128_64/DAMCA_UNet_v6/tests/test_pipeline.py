# -*- coding: utf-8 -*-
"""
tests/test_pipeline.py — Automated Unit & Contract Tests for DAMCA U-Net (Experiment 6 / DAMCA_UNet_v6).
"""

from copy import deepcopy
import numpy as np
import pytest
import torch

from configs import cfg, Config
from losses import SoftDiceLoss, CleanDAMCALoss, DeepSupervisionLoss
from models import DAMCAUNet3D
from models.blocks import DenseASPP3D
from data.preprocessing import (
    align_patch_size,
    build_patch_coord_channels,
    preprocess_mri,
    random_patch_crop,
)
from utils.inference_utils import (
    sliding_window_inference,
    postprocess_segmentation,
)
from utils.metrics import hausdorff_per_class

torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def restore_config():
    before = deepcopy(cfg.__dict__)
    yield
    cfg.__dict__.clear()
    cfg.__dict__.update(before)


def _make_small_cfg(dual_stem=True, use_aspp=True):
    c = Config()
    c.BASE_FEATURES = 12
    c.ASPP_GROWTH = 12
    c.GDSCAM_POOL = 2
    c.USE_DUAL_STEM = dual_stem
    c.USE_ASPP = use_aspp
    c.USE_CHECKPOINT = False
    c.DROPOUT = 0.0
    return c


def test_config_and_dense_aspp_cascade():
    """Verify Experiment 6 configuration: full 160 slices, 4-channel 3D coords, SoftDice+CE loss."""
    c = Config()
    assert tuple(c.PATCH_SIZE) == (160, 160, 80)
    assert tuple(c.WORK_SIZE) == (160, 384, 384)
    assert c.SAGITTAL_CROP_ENABLE is False
    assert c.GGF_ENABLE is False
    assert c.IN_CHANNELS == 4
    assert list(c.ASPP_DILATIONS) == [1, 2, 3, 5]
    assert c.DICE_WEIGHT == pytest.approx(1.0)
    assert c.CE_WEIGHT == pytest.approx(1.0)
    assert tuple(c.DS_WEIGHTS) == (1.0, 0.40, 0.20, 0.10, 0.05)

    aspp = DenseASPP3D(in_c=24, out_c=24, dilations=(1, 2, 3, 5), growth=8)
    assert len(aspp.branches) == 4
    assert [br.dilation for br in aspp.branches] == [1, 2, 3, 5]
    x = torch.randn(1, 24, 6, 8, 8)
    assert aspp(x).shape == x.shape


def test_damca_unet_forward_shapes_and_5_head_ds():
    """Verify .train() 5-tuple and .eval() single-tensor contract with 1-channel and 4-channel inputs."""
    x4 = torch.randn(1, 4, 16, 16, 16)
    x1 = torch.randn(1, 1, 16, 16, 16)
    for dual_stem, use_aspp in [(True, True), (False, True), (True, False)]:
        c = _make_small_cfg(dual_stem=dual_stem, use_aspp=use_aspp)
        model = DAMCAUNet3D(c)

        model.train()
        out_train = model(x4)
        assert isinstance(out_train, tuple) and len(out_train) == 5
        assert out_train[0].shape == (1, c.NUM_CLASSES, 16, 16, 16)

        model.eval()
        with torch.no_grad():
            out_eval = model(x1)
        assert isinstance(out_eval, torch.Tensor)
        assert out_eval.shape == (1, c.NUM_CLASSES, 16, 16, 16)


def test_finite_gradients_all_parameters():
    """Verify backward pass with 5-head DeepSupervisionLoss (SoftDice+CE) produces finite gradients."""
    c = _make_small_cfg(dual_stem=True, use_aspp=True)
    model = DAMCAUNet3D(c).train()
    criterion = DeepSupervisionLoss(c)

    x = torch.randn(1, 4, 16, 16, 16)
    y = torch.randint(0, c.NUM_CLASSES, (1, 16, 16, 16))

    outputs = model(x)
    loss = criterion(outputs, y)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_single_lcc_and_hole_filling_postprocessing():
    """Verify postprocess_segmentation removes detached bone islands >=2500 voxels and fills internal bone holes."""
    vol = np.zeros((32, 32, 32), dtype=np.int64)
    # Main Femur block (10x10x10 = 1000 voxels) with an internal 2x2x2 hole
    vol[2:12, 2:12, 2:12] = 1
    vol[6:8, 6:8, 6:8] = 0
    # Secondary detached false-positive Femur block (6x6x6 = 216 voxels, >10% of main)
    vol[20:26, 20:26, 20:26] = 1

    cleaned = postprocess_segmentation(
        vol,
        bone_idx=(1, 3),
        cartilage_idx=(2, 4, 5),
        keep_largest_bone_cc=True,
        fill_bone_holes=True,
    )
    # Detached secondary block must be completely removed
    assert np.all(cleaned[20:26, 20:26, 20:26] == 0)
    # Internal bone hole must be filled with class 1
    assert np.all(cleaned[6:8, 6:8, 6:8] == 1)
