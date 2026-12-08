"""Structured JSON, CSV, and Markdown reporting utilities."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from PIL import Image

from src.mask_parser import ExtractedComponentCrop, ParsedMaskBundle
from src.part_detector import InspectionResult
from src.registration import RegistrationResult


def inspection_to_dataframe(result: InspectionResult) -> pd.DataFrame:
    """Convert an ``InspectionResult`` into a flat Pandas DataFrame."""
    rows: list[dict[str, Any]] = []
    for c in result.components:
        rows.append(
            {
                "case_id": result.case_id,
                "sample_name": result.sample_name,
                "unique_id": c.unique_id,
                "stencil_value": c.stencil_value,
                "part_name": c.name,
                "category": c.category,
                "is_visible": c.is_visible,
                "status": c.status,
                "detection_score": c.detection_score,
                "pixel_area": c.pixel_area,
                "expected_location": json.dumps(c.expected_location) if c.expected_location else "",
                "detected_location": json.dumps(c.detected_location) if c.detected_location else "",
                "displacement_dx": c.displacement_px[0],
                "displacement_dy": c.displacement_px[1],
                "displacement_norm": c.displacement_norm,
                "used_physical_reference": c.used_physical_reference,
                "explanation": c.explanation,
            }
        )
    return pd.DataFrame(rows)


def inspection_to_dict(result: InspectionResult) -> dict[str, Any]:
    """Serialize an ``InspectionResult`` into a JSON-compatible dictionary."""
    return {
        "case_id": result.case_id,
        "sample_name": result.sample_name,
        "resolution": {"width": result.resolution[0], "height": result.resolution[1]},
        "used_physical_reference": result.used_physical_reference,
        "reference_sample_name": result.reference_sample_name,
        "dinov2_active": result.dinov2_active,
        "score_note": "detection_score is a heuristic multi-cue similarity score in [0, 1], not a calibrated probability.",
        "summary": result.summary_counts,
        "registration": {
            "selected_method": result.registration.selected_method,
            "applied": result.registration.applied,
            "quality_status": result.registration.quality_status,
            "needs_manual_review": result.registration.needs_manual_review,
            "ecc_before": round(result.registration.ecc_before, 4),
            "ecc_after": round(result.registration.ecc_after, 4),
            "corner_shift_px": round(result.registration.corner_shift_px, 2),
            "note": result.registration.note,
        },
        "warnings": result.warnings,
        "components": [asdict(c) for c in result.components],
    }


def save_inspection_reports(
    result: InspectionResult,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Write JSON and CSV reports for a single inspection run."""
    out_root = Path(output_dir) / result.case_id / result.sample_name
    out_root.mkdir(parents=True, exist_ok=True)

    json_path = out_root / "inspection_report.json"
    csv_path = out_root / "components.csv"

    payload = inspection_to_dict(result)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    df = inspection_to_dataframe(result)
    df.to_csv(csv_path, index=False)

    return {"json": json_path, "csv": csv_path}


def save_batch_summary(
    results: list[InspectionResult],
    output_dir: Path | str,
) -> Path:
    """Write an aggregate CSV summary across all inspected physical test images."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for r in results:
        counts = r.summary_counts
        summary_rows.append(
            {
                "case_id": r.case_id,
                "sample_name": r.sample_name,
                "width": r.resolution[0],
                "height": r.resolution[1],
                "total_components": counts["TOTAL"],
                "visible_components": counts["VISIBLE"],
                "present": counts["PRESENT"],
                "absent": counts["ABSENT"],
                "review_required": counts["REVIEW_REQUIRED"],
                "not_visible": counts["NOT_VISIBLE"],
                "used_physical_reference": r.used_physical_reference,
                "registration_method": r.registration.selected_method,
                "registration_applied": r.registration.applied,
            }
        )
    summary_path = out_dir / "batch_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    return summary_path


def extracted_components_to_dataframe(
    mask_bundle: ParsedMaskBundle,
    case_id: str,
) -> pd.DataFrame:
    """Convert a ``ParsedMaskBundle`` into a structured DataFrame of all listed components."""
    rows: list[dict[str, Any]] = []
    for comp in mask_bundle.components:
        cx, cy = comp.centroid if comp.centroid is not None else (None, None)
        x1, y1, x2, y2 = comp.bbox if comp.bbox is not None else (None, None, None, None)
        contour_pts = sum(int(len(c)) for c in comp.contours)
        rows.append(
            {
                "case_id": case_id,
                "unique_id": comp.unique_id,
                "name": comp.spec.name,
                "display_name": comp.display_name,
                "stencil_value": comp.spec.stencil_value,
                "node_id": comp.spec.node_id,
                "visibility_status": comp.visibility_status,
                "visibility_reason": comp.visibility_reason,
                "pixel_area": comp.cleaned_pixel_count,
                "raw_pixel_count": comp.raw_pixel_count,
                "interior_pixel_count": comp.interior_pixel_count,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "width_px": comp.width_px,
                "height_px": comp.height_px,
                "centroid_x": round(cx, 2) if cx is not None else None,
                "centroid_y": round(cy, 2) if cy is not None else None,
                "contour_count": len(comp.contours),
                "contour_points_total": contour_pts,
            }
        )
    return pd.DataFrame(rows)


def extracted_components_to_dict(
    mask_bundle: ParsedMaskBundle,
    case_id: str,
    image_resolution: tuple[int, int],
    crop_files: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Serialize component extraction metadata, contours, and channel encoding to JSON."""
    ch = mask_bundle.channel_info
    comp_entries: list[dict[str, Any]] = []
    for comp in mask_bundle.components:
        entry: dict[str, Any] = {
            "unique_id": comp.unique_id,
            "name": comp.spec.name,
            "display_name": comp.display_name,
            "stencil_value": comp.spec.stencil_value,
            "node_id": comp.spec.node_id,
            "visibility_status": comp.visibility_status,
            "visibility_reason": comp.visibility_reason,
            "pixel_area": comp.cleaned_pixel_count,
            "raw_pixel_count": comp.raw_pixel_count,
            "interior_pixel_count": comp.interior_pixel_count,
            "bbox": list(comp.bbox) if comp.bbox is not None else None,
            "width_px": comp.width_px,
            "height_px": comp.height_px,
            "centroid": (
                [round(comp.centroid[0], 2), round(comp.centroid[1], 2)]
                if comp.centroid is not None
                else None
            ),
            "contours": [cnt.tolist() for cnt in comp.contours],
        }
        if crop_files and comp.unique_id in crop_files:
            entry["extracted_files"] = crop_files[comp.unique_id]
        comp_entries.append(entry)

    return {
        "case_id": case_id,
        "resolution": {"width": image_resolution[0], "height": image_resolution[1]},
        "mask_channel": {
            "channel_index": ch.channel_index,
            "channel_name": ch.channel_name,
            "encoding": ch.encoding,
            "background_value": ch.background_value,
            "channel_nonzero_counts": ch.channel_nonzero_counts,
            "unique_values": ch.unique_values,
        },
        "summary": {
            "total_listed": len(mask_bundle.components),
            "visible": len(mask_bundle.visible_components),
            "not_visible": len(mask_bundle.non_visible_components),
            "zero_pixels": sum(
                1 for c in mask_bundle.non_visible_components if c.visibility_reason == "zero_pixels"
            ),
            "anti_alias_edge_artifact": sum(
                1
                for c in mask_bundle.non_visible_components
                if c.visibility_reason == "anti_alias_edge_artifact"
            ),
        },
        "components": comp_entries,
    }


def save_component_extraction_outputs(
    case_id: str,
    cad_rgb: np.ndarray,
    mask_bundle: ParsedMaskBundle,
    crops: dict[str, ExtractedComponentCrop],
    extraction_map_img: np.ndarray,
    extraction_grid_img: np.ndarray,
    output_dir: Path | str,
    save_individual_crops: bool = True,
) -> dict[str, Path]:
    """Save CAD component extraction JSON, CSV, visualizations, and individual crops."""
    ext_dir = Path(output_dir) / case_id / "extraction"
    ext_dir.mkdir(parents=True, exist_ok=True)

    crop_files_rel: dict[str, dict[str, str]] = {}
    if save_individual_crops:
        comp_dir = ext_dir / "components"
        comp_dir.mkdir(parents=True, exist_ok=True)
        for comp in mask_bundle.components:
            if not comp.is_visible:
                # Save full-size empty binary mask? Keep lightweight or save crop for visible + binary mask
                continue
            crop = crops.get(comp.unique_id)
            if crop is None:
                continue
            rgba_path = comp_dir / f"{comp.unique_id}.png"
            mask_path = comp_dir / f"{comp.unique_id}_mask.png"
            Image.fromarray(crop.rgba_crop).save(rgba_path)
            Image.fromarray(crop.binary_mask_crop).save(mask_path)
            crop_files_rel[comp.unique_id] = {
                "cad_crop_rgba": rgba_path.relative_to(ext_dir).as_posix(),
                "binary_mask_crop": mask_path.relative_to(ext_dir).as_posix(),
            }

    map_path = ext_dir / "cad_components_map.png"
    grid_path = ext_dir / "cad_components_grid.png"
    Image.fromarray(extraction_map_img).save(map_path)
    Image.fromarray(extraction_grid_img).save(grid_path)

    h, w = cad_rgb.shape[:2]
    json_path = ext_dir / "extracted_components.json"
    csv_path = ext_dir / "extracted_components.csv"

    payload = extracted_components_to_dict(
        mask_bundle, case_id=case_id, image_resolution=(w, h), crop_files=crop_files_rel
    )
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    df = extracted_components_to_dataframe(mask_bundle, case_id=case_id)
    df.to_csv(csv_path, index=False)

    return {
        "json": json_path,
        "csv": csv_path,
        "map_image": map_path,
        "grid_image": grid_path,
    }


def save_component_extraction_markdown_report(
    case_summaries: list[tuple[str, tuple[int, int], ParsedMaskBundle]],
    report_paths: list[Path],
) -> None:
    """Write a comprehensive Markdown Component Extraction Report across all test cases."""
    lines: list[str] = [
        "# CAD Component Extraction Report",
        "",
        "Automated component segmentation extraction, stencil channel verification, and visibility classification across all test cases.",
        "",
        "## Overview Summary",
        "",
        "| Test Case | Resolution | Mask Channel | Total Listed | VISIBLE | NOT_VISIBLE (Zero Pixels) | NOT_VISIBLE (Edge Artifact) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for case_id, (w, h), bundle in case_summaries:
        ch = bundle.channel_info
        n_zero = sum(
            1 for c in bundle.non_visible_components if c.visibility_reason == "zero_pixels"
        )
        n_aa = sum(
            1
            for c in bundle.non_visible_components
            if c.visibility_reason == "anti_alias_edge_artifact"
        )
        lines.append(
            f"| {case_id} | {w}x{h} | `{ch.channel_name}` (idx {ch.channel_index}) | "
            f"{len(bundle.components)} | {len(bundle.visible_components)} | {n_zero} | {n_aa} |"
        )

    for case_id, (w, h), bundle in case_summaries:
        ch = bundle.channel_info
        lines.extend(
            [
                "",
                f"---",
                "",
                f"## {case_id} ({w}x{h})",
                "",
                f"- **Mask Encoding:** {ch.encoding}",
                f"- **Channel Non-Zero Pixels:** `R={ch.channel_nonzero_counts.get('R', 0):,}`, "
                f"`G={ch.channel_nonzero_counts.get('G', 0):,}`, `B={ch.channel_nonzero_counts.get('B', 0):,}`",
                f"- **Components:** {len(bundle.components)} total (`{len(bundle.visible_components)}` `VISIBLE`, `{len(bundle.non_visible_components)}` `NOT_VISIBLE`)",
                "",
                "### Visible Components Extracted",
                "",
                "| Stencil ID | Unique ID | Name | BBox (x1, y1, x2, y2) | Size (W x H) | Centroid (cx, cy) | Pixel Area | Contours |",
                "|---:|---|---|---|---:|---|---:|---:|",
            ]
        )
        for comp in bundle.visible_components:
            cx, cy = comp.centroid if comp.centroid else (0.0, 0.0)
            lines.append(
                f"| {comp.spec.stencil_value} | `{comp.unique_id}` | {comp.display_name} | "
                f"`{comp.bbox}` | {comp.width_px}x{comp.height_px} | "
                f"({cx:.1f}, {cy:.1f}) | {comp.cleaned_pixel_count:,} | {len(comp.contours)} |"
            )

        lines.extend(
            [
                "",
                "### Non-Visible Components (`NOT_VISIBLE`)",
                "",
                "| Stencil ID | Unique ID | Name | Status | Reason | Raw Pixels | 3x3 Interior Pixels |",
                "|---:|---|---|---|---|---:|---:|",
            ]
        )
        for comp in bundle.non_visible_components:
            lines.append(
                f"| {comp.spec.stencil_value} | `{comp.unique_id}` | {comp.display_name} | "
                f"`{comp.visibility_status}` | {comp.visibility_reason} | "
                f"{comp.raw_pixel_count:,} | {comp.interior_pixel_count:,} |"
            )

    content = "\n".join(lines) + "\n"
    for rp in report_paths:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(content, encoding="utf-8")


def save_registration_outputs(
    case_id: str,
    sample_name: str,
    cad_rgb: np.ndarray,
    physical_rgb: np.ndarray,
    reg: RegistrationResult,
    vis_dict: dict[str, np.ndarray],
    output_dir: Path | str,
) -> dict[str, Path]:
    """Save Phase 4 registration images, metrics JSON, and candidate benchmark CSV."""
    reg_dir = Path(output_dir) / "registration" / case_id / sample_name
    reg_dir.mkdir(parents=True, exist_ok=True)

    p_cad = reg_dir / "01_original_cad.png"
    p_phys = reg_dir / "02_original_physical.png"
    p_aligned = reg_dir / "03_aligned_physical.png"
    p_overlay = reg_dir / "04_cad_real_overlay.png"
    p_edges = reg_dir / "05_edge_comparison.png"
    p_prep = reg_dir / "06_preprocessing_stages.png"

    Image.fromarray(cad_rgb).save(p_cad)
    Image.fromarray(physical_rgb).save(p_phys)
    Image.fromarray(vis_dict["aligned_physical"]).save(p_aligned)
    Image.fromarray(vis_dict["cad_real_overlay"]).save(p_overlay)
    Image.fromarray(vis_dict["edge_comparison"]).save(p_edges)
    Image.fromarray(vis_dict["preprocessing_stages"]).save(p_prep)

    cand_rows = [
        {
            "method": c.method,
            "plausible": c.plausible,
            "rejection_reason": c.rejection_reason,
            "scale_x": c.scale_x,
            "scale_y": c.scale_y,
            "rotation_deg": c.rotation_deg,
            "shear": c.shear,
            "corner_shift_px": c.corner_shift_px,
            "grad_ncc": c.grad_ncc,
            "edge_recall": c.edge_recall,
            "edge_precision": c.edge_precision,
            "edge_f1": c.edge_f1,
            "chamfer_dist_px": c.chamfer_dist_px,
            "inliers": c.inliers,
            "total_matches": c.total_matches,
            "runtime_ms": c.runtime_ms,
        }
        for c in reg.candidates
    ]

    csv_path = reg_dir / "registration_candidates.csv"
    pd.DataFrame(cand_rows).to_csv(csv_path, index=False)

    json_path = reg_dir / "registration_report.json"
    payload = {
        "case_id": case_id,
        "sample_name": sample_name,
        "selected_method": reg.selected_method,
        "applied": reg.applied,
        "quality_status": reg.quality_status,
        "needs_manual_review": reg.needs_manual_review,
        "ecc_before": round(reg.ecc_before, 4),
        "ecc_after": round(reg.ecc_after, 4),
        "corner_shift_px": round(reg.corner_shift_px, 2),
        "warp_matrix_cad_to_phys": reg.warp_matrix.tolist(),
        "warp_matrix_phys_to_cad": reg.phys_to_cad_matrix.tolist(),
        "note": reg.note,
        "candidates": cand_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "original_cad": p_cad,
        "original_physical": p_phys,
        "aligned_physical": p_aligned,
        "overlay": p_overlay,
        "edge_comparison": p_edges,
        "preprocessing_stages": p_prep,
        "json": json_path,
        "csv": csv_path,
    }


def save_registration_quality_markdown_report(
    records: list[tuple[str, str, tuple[int, int], RegistrationResult]],
    output_dir: Path | str,
    report_paths: list[Path],
) -> Path:
    """Save aggregate registration summary CSV and Markdown quality report."""
    reg_root = Path(output_dir) / "registration"
    reg_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for case_id, sample_name, (w, h), reg in records:
        fm = reg.final_metrics
        summary_rows.append(
            {
                "case_id": case_id,
                "sample_name": sample_name,
                "resolution": f"{w}x{h}",
                "selected_method": reg.selected_method,
                "applied": reg.applied,
                "quality_status": reg.quality_status,
                "needs_manual_review": reg.needs_manual_review,
                "grad_ncc_before": round(reg.ecc_before, 4),
                "grad_ncc_after": round(reg.ecc_after, 4),
                "edge_f1": fm.edge_f1 if fm else 0.0,
                "chamfer_dist_px": fm.chamfer_dist_px if fm else 0.0,
                "corner_shift_px": round(reg.corner_shift_px, 2),
            }
        )

    summary_csv = reg_root / "registration_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    lines = [
        "# Registration Quality & Method Evaluation Report",
        "",
        "Benchmark of preprocessing and CAD-to-physical alignment methods anchored strictly on stable assembly structures.",
        "",
        "## Summary Across All 5 Physical Images",
        "",
        "| Test Case | Physical Image | Resolution | Selected Method | Applied Warp | Quality Status | Manual Review | Grad NCC (Before -> After) | Edge F1 | Chamfer (px) | Corner Shift (px) |",
        "|---|---|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for case_id, sample_name, (w, h), reg in records:
        fm = reg.final_metrics
        f1 = fm.edge_f1 if fm else 0.0
        ch_d = fm.chamfer_dist_px if fm else 0.0
        flag = "YES" if reg.needs_manual_review else "NO"
        lines.append(
            f"| {case_id} | `{sample_name}` | {w}x{h} | `{reg.selected_method}` | {reg.applied} | "
            f"`{reg.quality_status}` | **{flag}** | {reg.ecc_before:.3f} -> {reg.ecc_after:.3f} | "
            f"{f1:.3f} | {ch_d:.1f} | {reg.corner_shift_px:.1f} |"
        )

    for case_id, sample_name, (w, h), reg in records:
        lines.extend(
            [
                "",
                "---",
                "",
                f"## {case_id} / `{sample_name}` ({w}x{h})",
                "",
                f"- **Selected Method:** `{reg.selected_method}` (`applied={reg.applied}`)",
                f"- **Quality Status:** `{reg.quality_status}` (`needs_manual_review={reg.needs_manual_review}`)",
                f"- **Decision Note:** {reg.note}",
                "",
                "| Method | Plausible | Rejection / Status | Scale (sx, sy) | Rot (deg) | Corner Shift (px) | Grad NCC | Edge F1 | Chamfer (px) | Inliers/Matches | Time (ms) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in reg.candidates:
            lines.append(
                f"| `{c.method}` | {c.plausible} | {c.rejection_reason} | "
                f"({c.scale_x:.3f}, {c.scale_y:.3f}) | {c.rotation_deg:.2f} | "
                f"{c.corner_shift_px:.1f} | {c.grad_ncc:.3f} | {c.edge_f1:.3f} | "
                f"{c.chamfer_dist_px:.1f} | {c.inliers}/{c.total_matches} | {c.runtime_ms:.1f} |"
            )

    content = "\n".join(lines) + "\n"
    for rp in report_paths:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(content, encoding="utf-8")

    return summary_csv

