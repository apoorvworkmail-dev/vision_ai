"""Tests for Phase 4 preprocessing stages, 5-method registration, plausibility gates, and review flags."""

from __future__ import annotations

import numpy as np

from src.config import DEFAULT_PROJECT_ROOT, InspectionConfig
from src.data_loader import ComponentSpec, discover_test_cases, load_inspection_sample
from src.mask_parser import parse_component_masks
from src.preprocessing import (
    apply_clahe,
    detect_canny_edges,
    extract_gradient_magnitude,
    normalize_lighting,
    normalize_resolution_pair,
    preprocess_pair,
    reduce_noise,
    to_grayscale,
)
from src.registration import align_cad_to_physical, validate_affine_plausibility, warp_physical_to_cad


DATASET_DIR = DEFAULT_PROJECT_ROOT / "dataset"


def test_preprocessing_stages_and_resolution_normalization() -> None:
    cad = np.zeros((120, 160, 3), dtype=np.uint8)
    cad[20:100, 30:130] = [40, 80, 110]
    phys = np.full((120, 160, 3), 130, dtype=np.uint8)
    phys[20:100, 30:130] = [95, 95, 95]
    stencil = np.zeros((120, 160), dtype=np.uint8)
    stencil[20:100, 30:130] = 32

    c_res, p_res, m_res, scale = normalize_resolution_pair(cad, phys, stencil, target_max_dim=80)
    assert scale == 0.5
    assert c_res.shape == (60, 80, 3)
    assert p_res.shape == (60, 80, 3)
    assert m_res is not None and m_res.shape == (60, 80)
    assert set(np.unique(m_res).tolist()).issubset({0, 32})

    g = to_grayscale(p_res)
    lit = normalize_lighting(p_res)
    cl = apply_clahe(lit)
    dn = reduce_noise(cl, method="bilateral")
    gx, gy, mag = extract_gradient_magnitude(dn)
    edges = detect_canny_edges(dn)
    assert g.shape == lit.shape == cl.shape == dn.shape == mag.shape == edges.shape == (60, 80)
    assert float(mag.max()) > 0.0


def test_validate_affine_plausibility_rejects_implausible_warps() -> None:
    cfg = InspectionConfig()
    # Excessive stretch (scale_x = 1.35)
    stretch = np.array([[1.35, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    ok, reason, *_ = validate_affine_plausibility(stretch, 1000, 800, cfg)
    assert not ok
    assert "scale_x" in reason

    # Excessive rotation (25 deg)
    theta = np.radians(25.0)
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0]], dtype=np.float32)
    ok, reason, *_ = validate_affine_plausibility(rot, 1000, 800, cfg)
    assert not ok
    assert "rotation" in reason

    # Reflection / negative determinant
    flip = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    ok, reason, *_ = validate_affine_plausibility(flip, 1000, 800, cfg)
    assert not ok
    assert "determinant" in reason


def test_pre_aligned_mode_and_manual_review_flag_on_unaligned_noise() -> None:
    # Uncorrelated synthetic noise -> registration quality insufficient -> manual review flag
    rng = np.random.default_rng(7)
    cad = np.zeros((160, 200, 3), dtype=np.uint8)
    cad[30:130, 40:160] = [60, 90, 120]
    mask_rgb = np.zeros((160, 200, 3), dtype=np.uint8)
    mask_rgb[30:130, 40:160, 0] = 1
    phys = rng.integers(0, 255, size=(160, 200, 3), dtype=np.uint8)

    specs = [ComponentSpec(0, "Box", 1)]
    mb = parse_component_masks(mask_rgb, specs)

    cfg_pre = InspectionConfig(registration_mode="pre_aligned", enable_registration=False)
    prep = preprocess_pair(cad, phys, mb, config=cfg_pre)
    reg_pre = align_cad_to_physical(prep, config=cfg_pre)
    assert reg_pre.selected_method == "pre_aligned"
    assert reg_pre.applied is False
    assert reg_pre.needs_manual_review is True
    assert reg_pre.quality_status == "LOW_QUALITY_REVIEW"


def test_real_dataset_benchmarks_all_five_methods() -> None:
    cfg = InspectionConfig(dataset_dir=DATASET_DIR)
    descs = {d.case_id: d for d in discover_test_cases(DATASET_DIR, config=cfg)}

    for cid in ("TestCase1", "TestCase2"):
        desc = descs[cid]
        loaded = load_inspection_sample(desc, desc.physical_paths[0], cfg)
        mb = parse_component_masks(loaded.mask_rgb, loaded.components, cfg)
        prep = preprocess_pair(loaded.cad_rgb, loaded.physical_rgb, mb, config=cfg)
        reg = align_cad_to_physical(prep, config=cfg)

        methods = {c.method for c in reg.candidates}
        assert methods == {"pre_aligned", "sift_ransac", "orb_ransac", "ecc", "edge_based"}
        assert reg.quality_status == "GOOD"
        assert reg.needs_manual_review is False

        aligned = warp_physical_to_cad(loaded.physical_rgb, reg)
        assert aligned.shape == loaded.physical_rgb.shape

