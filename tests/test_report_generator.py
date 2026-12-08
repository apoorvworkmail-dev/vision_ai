"""Unit tests for JSON, CSV, and Markdown reporting outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import ComponentSpec
from src.mask_parser import parse_component_masks
from src.part_detector import ComponentDetectionResult, InspectionResult
from src.registration import CandidateTransformReport, RegistrationResult
from src.report_generator import (
    extracted_components_to_dataframe,
    extracted_components_to_dict,
    inspection_to_dataframe,
    inspection_to_dict,
    save_batch_summary,
    save_component_extraction_markdown_report,
    save_inspection_reports,
    save_registration_quality_markdown_report,
)


def _dummy_inspection_result() -> InspectionResult:
    id_mat = np.eye(2, 3, dtype=np.float32)
    cand = CandidateTransformReport(
        method="pre_aligned",
        warp_matrix=id_mat,
        phys_to_cad_matrix=id_mat,
        plausible=True,
        rejection_reason="OK",
        scale_x=1.0,
        scale_y=1.0,
        rotation_deg=0.0,
        shear=0.0,
        corner_shift_px=0.0,
        grad_ncc=0.5,
        edge_recall=0.8,
        edge_precision=0.8,
        edge_f1=0.8,
        chamfer_dist_px=4.0,
        inliers=0,
        total_matches=0,
        runtime_ms=1.0,
    )
    reg = RegistrationResult(
        warp_matrix=id_mat,
        phys_to_cad_matrix=id_mat,
        ecc_before=0.5,
        ecc_after=0.5,
        corner_shift_px=0.0,
        applied=False,
        selected_method="pre_aligned",
        quality_status="GOOD",
        needs_manual_review=False,
        note="Pre-aligned",
        final_metrics=cand,
        candidates=[cand],
    )
    comps = [
        ComponentDetectionResult(
            name="Box",
            unique_id="sv001_Box",
            stencil_value=1,
            node_id=0,
            category="structural",
            is_visible=True,
            status="PRESENT",
            detection_score=0.91,
            pixel_area=5000,
            expected_location={"bbox": [10, 10, 80, 80], "centroid": [45.0, 45.0]},
            detected_location={"bbox": [10, 10, 80, 80], "centroid": [45.0, 45.0], "displacement_px": [0, 0], "displacement_norm": 0.0},
            bbox=(10, 10, 80, 80),
            centroid=(45.0, 45.0),
            displacement_px=(0, 0),
            displacement_norm=0.0,
            used_physical_reference=False,
            metrics={"edge_correspondence": 0.9},
            explanation="Verified",
        ),
        ComponentDetectionResult(
            name="Bolt_Missing",
            unique_id="sv002_Bolt_Missing",
            stencil_value=2,
            node_id=0,
            category="fastener",
            is_visible=True,
            status="ABSENT",
            detection_score=0.18,
            pixel_area=400,
            expected_location={"bbox": [20, 20, 40, 40], "centroid": [30.0, 30.0]},
            detected_location=None,
            bbox=(20, 20, 40, 40),
            centroid=(30.0, 30.0),
            displacement_px=(0, 0),
            displacement_norm=0.0,
            used_physical_reference=False,
            metrics={"hole_penalty": 0.30},
            explanation="Empty hole",
        ),
        ComponentDetectionResult(
            name="OccludedNut",
            unique_id="sv003_OccludedNut",
            stencil_value=3,
            node_id=0,
            category="fastener",
            is_visible=False,
            status="NOT_VISIBLE",
            detection_score=0.0,
            pixel_area=0,
            expected_location=None,
            detected_location=None,
            bbox=None,
            centroid=None,
            displacement_px=(0, 0),
            displacement_norm=0.0,
            used_physical_reference=False,
            metrics={},
            explanation="Zero pixels",
        ),
    ]
    return InspectionResult(
        case_id="SyntheticCase",
        sample_name="BG_00",
        resolution=(100, 100),
        registration=reg,
        components=comps,
        warnings=[],
    )


def test_inspection_reports_and_batch_summary(tmp_path: Path) -> None:
    res = _dummy_inspection_result()
    df = inspection_to_dataframe(res)
    assert list(df["status"]) == ["PRESENT", "ABSENT", "NOT_VISIBLE"]
    assert "unique_id" in df.columns and "detection_score" in df.columns

    d = inspection_to_dict(res)
    assert d["summary"]["PRESENT"] == 1
    assert d["summary"]["ABSENT"] == 1
    assert d["summary"]["NOT_VISIBLE"] == 1

    paths = save_inspection_reports(res, tmp_path)
    assert paths["json"].is_file() and paths["csv"].is_file()
    loaded_json = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(loaded_json["components"]) == 3

    batch_csv = save_batch_summary([res], tmp_path)
    bdf = pd.read_csv(batch_csv)
    assert int(bdf.loc[0, "absent"]) == 1
    assert int(bdf.loc[0, "not_visible"]) == 1


def test_extraction_and_registration_markdown_reports(tmp_path: Path) -> None:
    mask_rgb = np.zeros((30, 30, 3), dtype=np.uint8)
    mask_rgb[5:15, 5:15, 0] = 1
    specs = [ComponentSpec(0, "Plate", 1), ComponentSpec(0, "Hidden", 2)]
    bundle = parse_component_masks(mask_rgb, specs)

    edf = extracted_components_to_dataframe(bundle, "CaseX")
    assert list(edf["visibility_status"]) == ["VISIBLE", "NOT_VISIBLE"]
    ed = extracted_components_to_dict(bundle, "CaseX", (30, 30))
    assert ed["summary"]["visible"] == 1 and ed["summary"]["not_visible"] == 1

    ext_md = tmp_path / "ext.md"
    save_component_extraction_markdown_report([("CaseX", (30, 30), bundle)], [ext_md])
    assert "CaseX" in ext_md.read_text(encoding="utf-8")

    res = _dummy_inspection_result()
    reg_md = tmp_path / "reg.md"
    reg_csv = save_registration_quality_markdown_report(
        [("SyntheticCase", "BG_00", (100, 100), res.registration)],
        tmp_path,
        [reg_md],
    )
    assert reg_csv.is_file() and reg_md.is_file()
    assert "pre_aligned" in reg_md.read_text(encoding="utf-8")

