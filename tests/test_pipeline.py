"""End-to-end Phase 5 hybrid detection verification tests across TestCase1 and TestCase2."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import DEFAULT_PROJECT_ROOT, InspectionConfig
from src.data_loader import ComponentSpec, discover_test_cases, load_inspection_sample
from src.mask_parser import parse_component_masks
from src.part_detector import (
    ComponentDetectionResult,
    build_verified_physical_reference,
    detect_components,
)
from src.preprocessing import preprocess_pair
from src.registration import align_cad_to_physical


DATASET_DIR = DEFAULT_PROJECT_ROOT / "dataset"


def _run_case(
    case_id: str,
    phys_filename: str,
    use_verified_ref: bool = True,
) -> dict[str, ComponentDetectionResult]:
    cfg = InspectionConfig(dataset_dir=DATASET_DIR, use_verified_reference=use_verified_ref)
    descs = {d.case_id: d for d in discover_test_cases(DATASET_DIR, config=cfg)}
    desc = descs[case_id]
    phys = next(p for p in desc.physical_paths if p.name == phys_filename)

    verified_ref = None
    if use_verified_ref and len(desc.physical_paths) > 1 and phys != desc.physical_paths[0]:
        ref_loaded = load_inspection_sample(desc, desc.physical_paths[0], cfg)
        ref_mb = parse_component_masks(ref_loaded.mask_rgb, ref_loaded.components, cfg)
        ref_prep = preprocess_pair(ref_loaded.cad_rgb, ref_loaded.physical_rgb, ref_mb, cfg)
        ref_reg = align_cad_to_physical(ref_prep, cfg)
        verified_ref = build_verified_physical_reference(
            ref_loaded.case_id, ref_loaded.sample_name, ref_prep, ref_mb, ref_reg, cfg
        )

    loaded = load_inspection_sample(desc, phys, cfg)
    mask_bundle = parse_component_masks(loaded.mask_rgb, loaded.components, cfg)
    prep = preprocess_pair(loaded.cad_rgb, loaded.physical_rgb, mask_bundle, cfg)
    reg = align_cad_to_physical(prep, cfg)
    res = detect_components(
        loaded.case_id,
        loaded.sample_name,
        prep,
        mask_bundle,
        reg,
        cfg,
        verified_reference=verified_ref,
    )
    return {c.name: c for c in res.components}


def test_testcase1_reference_and_missing_top_right_assembly() -> None:
    by_name = _run_case("TestCase1", "BG_00_TestImage.png", use_verified_ref=True)
    assert by_name["large_washer_1"].status == "ABSENT"
    assert by_name["hex nut style 1 gradeab_iso-7_BRep_1.021"].status == "ABSENT"
    assert by_name["box"].status == "PRESENT"
    assert by_name["hex nut style 1 gradeab_iso-7_BRep_1.017"].status == "PRESENT"
    assert by_name["side_cover"].status == "NOT_VISIBLE"


def test_testcase1_displaced_components_flagged_review_required() -> None:
    by_name = _run_case("TestCase1", "BG_00_TestImage2.png", use_verified_ref=True)
    assert by_name["large_washer_1"].status == "REVIEW_REQUIRED"
    assert by_name["hex nut style 1 gradeab_iso-7_BRep_1.021"].status == "REVIEW_REQUIRED"
    assert by_name["large_washer_1"].detected_location is not None
    assert by_name["hex nut style 1 gradeab_iso-7_BRep_1.021"].displacement_norm > 20.0


def test_testcase1_missing_nut_washer_intact_cad_only_and_ref() -> None:
    for use_ref in (False, True):
        by_name = _run_case("TestCase1", "BG_00_TestImage3.png", use_verified_ref=use_ref)
        assert by_name["hex nut style 1 gradeab_iso-7_BRep_1.017"].status == "ABSENT"
        assert by_name["large_washer_4"].status == "PRESENT"


def test_testcase2_missing_top_cover_bolts_without_physical_ref() -> None:
    by_name = _run_case("TestCase2", "BG_00.png", use_verified_ref=False)
    assert by_name["Box"].status == "PRESENT"
    assert by_name["Side cover-1"].status == "PRESENT"
    assert by_name["Bolts_M8_2"].status == "ABSENT"
    assert by_name["Bolts_M8_1"].status == "ABSENT"
    assert by_name["Bolts_M8_4"].status == "PRESENT"
    assert by_name["Bolts_M8_3"].status == "PRESENT"
    assert by_name["Side cover 2"].status == "NOT_VISIBLE"


def test_empty_hole_and_non_visible_classification() -> None:
    """Empty circular dark bolt holes must not be classified PRESENT, and occluded parts must stay NOT_VISIBLE."""
    h, w = 240, 240
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    cad[30:210, 30:210] = [50, 80, 95]  # Plate
    cv2.circle(cad, (120, 120), 22, (200, 170, 30), -1)  # CAD bolt

    r_plane = np.zeros((h, w), dtype=np.uint8)
    r_plane[30:210, 30:210] = 1
    cv2.circle(r_plane, (120, 120), 22, 2, -1)
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask_rgb[:, :, 0] = r_plane

    phys = np.full((h, w, 3), 180, dtype=np.uint8)
    phys[30:210, 30:210] = [125, 125, 125]  # Grey steel plate
    cv2.circle(phys, (120, 120), 18, (75, 75, 75), -1)  # Empty recessed circular hole
    cv2.circle(phys, (120, 120), 18, (105, 105, 105), 2)

    specs = [
        ComponentSpec(0, "Box", 1),
        ComponentSpec(0, "Bolt_Hole", 2),
        ComponentSpec(0, "HiddenWasher", 3),
    ]
    cfg = InspectionConfig(enable_registration=False, registration_mode="pre_aligned")
    mb = parse_component_masks(mask_rgb, specs, cfg)
    prep = preprocess_pair(cad, phys, mb, cfg)
    reg = align_cad_to_physical(prep, cfg)
    res = detect_components("Synthetic", "BG_00", prep, mb, reg, cfg)
    by_name = {c.name: c for c in res.components}

    assert by_name["HiddenWasher"].status == "NOT_VISIBLE"
    assert by_name["Bolt_Hole"].status in ("ABSENT", "REVIEW_REQUIRED")
    assert by_name["Bolt_Hole"].status != "PRESENT"


def test_brightness_shift_robustness_on_testcase2() -> None:
    cfg = InspectionConfig(dataset_dir=DATASET_DIR, use_verified_reference=False)
    desc = next(d for d in discover_test_cases(DATASET_DIR, cfg) if d.case_id == "TestCase2")
    loaded = load_inspection_sample(desc, desc.physical_paths[0], cfg)
    bright_phys = np.clip(loaded.physical_rgb.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    mb = parse_component_masks(loaded.mask_rgb, loaded.components, cfg)
    prep = preprocess_pair(loaded.cad_rgb, bright_phys, mb, cfg)
    reg = align_cad_to_physical(prep, cfg)
    res = detect_components(loaded.case_id, loaded.sample_name, prep, mb, reg, cfg)
    by_name = {c.name: c for c in res.components}
    assert by_name["Bolts_M8_2"].status == "ABSENT"
    assert by_name["Bolts_M8_1"].status == "ABSENT"
    assert by_name["Bolts_M8_4"].status == "PRESENT"
    assert by_name["Bolts_M8_3"].status == "PRESENT"
