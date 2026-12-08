"""Independent QA evaluation, ablation, threshold sweep, and robustness stress-testing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InspectionConfig
from src.data_loader import discover_test_cases, load_inspection_sample
from src.mask_parser import parse_component_masks
from src.part_detector import (
    build_verified_physical_reference,
    detect_components,
)
from src.preprocessing import preprocess_pair
from src.registration import align_cad_to_physical


GT_PATH = PROJECT_ROOT / "docs" / "ground_truth_annotations.json"


def _compute_metrics_from_pairs(
    pairs: list[tuple[str, str, float, str, str]],
) -> dict[str, Any]:
    """Compute metrics on (gt_label, pred_status, score, img_key, name).

    Reliable binary metrics are computed strictly over GT in {PRESENT, ABSENT}.
    Predictions of REVIEW_REQUIRED on reliable items count as non-correct in strict
    accuracy and are tracked separately in review_required_rate.
    """
    all_gt = ["PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE"]
    all_pred = ["PRESENT", "ABSENT", "REVIEW_REQUIRED", "NOT_VISIBLE"]
    cm = {g: {p: 0 for p in all_pred} for g in all_gt}
    for g, p, *_ in pairs:
        cm[g][p] += 1

    not_vis_leaks = sum(1 for g, p, *_ in pairs if g == "NOT_VISIBLE" and p != "NOT_VISIBLE")
    visible_preds = [x for x in pairs if x[0] != "NOT_VISIBLE"]
    review_rate = (
        sum(1 for _, p, *_ in visible_preds if p == "REVIEW_REQUIRED") / float(max(1, len(visible_preds)))
    )

    reliable = [x for x in pairs if x[0] in ("PRESENT", "ABSENT")]
    n_rel = len(reliable)
    correct = sum(1 for g, p, *_ in reliable if g == p)
    strict_acc = correct / float(max(1, n_rel))

    # Missing-component detection (positive class = ABSENT)
    tp_abs = sum(1 for g, p, *_ in reliable if g == "ABSENT" and p == "ABSENT")
    fp_abs = sum(1 for g, p, *_ in reliable if g == "PRESENT" and p == "ABSENT")
    fn_abs = sum(1 for g, p, *_ in reliable if g == "ABSENT" and p != "ABSENT")
    miss_prec = tp_abs / float(max(1, tp_abs + fp_abs)) if (tp_abs + fp_abs) > 0 else 1.0
    miss_rec = tp_abs / float(max(1, tp_abs + fn_abs)) if (tp_abs + fn_abs) > 0 else 1.0
    miss_f1 = (2 * miss_prec * miss_rec / (miss_prec + miss_rec)) if (miss_prec + miss_rec) > 0 else 0.0

    # Present-component class (positive class = PRESENT)
    tp_pre = sum(1 for g, p, *_ in reliable if g == "PRESENT" and p == "PRESENT")
    fp_pre = sum(1 for g, p, *_ in reliable if g == "ABSENT" and p == "PRESENT")
    fn_pre = sum(1 for g, p, *_ in reliable if g == "PRESENT" and p != "PRESENT")
    pre_prec = tp_pre / float(max(1, tp_pre + fp_pre)) if (tp_pre + fp_pre) > 0 else 1.0
    pre_rec = tp_pre / float(max(1, tp_pre + fn_pre)) if (tp_pre + fn_pre) > 0 else 1.0
    pre_f1 = (2 * pre_prec * pre_rec / (pre_prec + pre_rec)) if (pre_prec + pre_rec) > 0 else 0.0

    macro_f1 = 0.5 * (miss_f1 + pre_f1)
    errors = [
        {"image": img, "component": name, "gt": g, "pred": p, "score": sc}
        for g, p, sc, img, name in pairs
        if (g in ("PRESENT", "ABSENT") and p != g) or (g == "UNCERTAIN" and p != "REVIEW_REQUIRED")
    ]

    return {
        "n_total": len(pairs),
        "n_reliable_visible": n_rel,
        "strict_accuracy": round(strict_acc, 4),
        "present_precision": round(pre_prec, 4),
        "present_recall": round(pre_rec, 4),
        "present_f1": round(pre_f1, 4),
        "missing_precision": round(miss_prec, 4),
        "missing_recall": round(miss_rec, 4),
        "missing_f1": round(miss_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "review_required_rate": round(review_rate, 4),
        "not_visible_leaks": not_vis_leaks,
        "confusion_matrix": cm,
        "errors_and_uncertain_outcomes": errors,
    }


def run_eval_pass(
    gt_data: dict[str, Any],
    cfg: InspectionConfig,
    perturbation: str = "none",
    case_filter: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    """Run full pipeline across matching dataset images and compare to independent GT."""
    descs = discover_test_cases(cfg.dataset_dir, config=cfg)
    pairs: list[tuple[str, str, float, str, str]] = []
    cue_records: list[dict[str, Any]] = []
    timings: list[float] = []

    rng = np.random.default_rng(42)

    for desc in descs:
        verified_ref = None
        if cfg.use_verified_reference and len(desc.physical_paths) > 1:
            ref_loaded = load_inspection_sample(desc, desc.physical_paths[0], cfg)
            ref_mb = parse_component_masks(ref_loaded.mask_rgb, ref_loaded.components, cfg)
            ref_prep = preprocess_pair(ref_loaded.cad_rgb, ref_loaded.physical_rgb, ref_mb, cfg)
            ref_reg = align_cad_to_physical(ref_prep, cfg)
            verified_ref = build_verified_physical_reference(
                ref_loaded.case_id, ref_loaded.sample_name, ref_prep, ref_mb, ref_reg, cfg
            )

        for phys_path in desc.physical_paths:
            img_key = f"{desc.case_id}/{phys_path.name}"
            if case_filter is not None and img_key not in case_filter:
                continue

            loaded = load_inspection_sample(desc, phys_path, cfg)
            phys = loaded.physical_rgb.copy()

            # Optional stress-test perturbation on the physical test image
            if perturbation == "bright_+30":
                phys = np.clip(phys.astype(np.int16) + 30, 0, 255).astype(np.uint8)
            elif perturbation == "bright_-30":
                phys = np.clip(phys.astype(np.int16) - 30, 0, 255).astype(np.uint8)
            elif perturbation == "noise_12":
                phys = np.clip(phys.astype(np.float32) + rng.normal(0, 12.0, phys.shape), 0, 255).astype(np.uint8)
            elif perturbation == "noise_24":
                phys = np.clip(phys.astype(np.float32) + rng.normal(0, 24.0, phys.shape), 0, 255).astype(np.uint8)
            elif perturbation == "shift_15_12":
                h, w = phys.shape[:2]
                m = np.float32([[1, 0, 15], [0, 1, -12]])
                phys = cv2.warpAffine(phys, m, (w, h), borderMode=cv2.BORDER_REFLECT101)
            elif perturbation == "rot_1.5deg":
                h, w = phys.shape[:2]
                m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 1.5, 1.0)
                phys = cv2.warpAffine(phys, m, (w, h), borderMode=cv2.BORDER_REFLECT101)

            t0 = time.perf_counter()
            mb = parse_component_masks(loaded.mask_rgb, loaded.components, cfg)
            prep = preprocess_pair(loaded.cad_rgb, phys, mb, cfg)
            reg = align_cad_to_physical(prep, cfg)
            use_ref = (
                verified_ref
                if (verified_ref is not None and phys_path != desc.physical_paths[0])
                else None
            )
            res = detect_components(
                loaded.case_id,
                loaded.sample_name,
                prep,
                mb,
                reg,
                cfg,
                warnings=loaded.warnings,
                verified_reference=use_ref,
            )
            timings.append(time.perf_counter() - t0)

            gt_map = {e["stencil_value"]: e for e in gt_data["images"][img_key]}
            for comp in res.components:
                gt_lbl = gt_map[comp.stencil_value]["ground_truth"]
                pairs.append((gt_lbl, comp.status, comp.detection_score, img_key, comp.name))
                if comp.is_visible and comp.category != "structural":
                    cue_records.append(
                        {
                            "image": img_key,
                            "case_id": desc.case_id,
                            "name": comp.name,
                            "sv": comp.stencil_value,
                            "category": comp.category,
                            "gt": gt_lbl,
                            "pred": comp.status,
                            **comp.metrics,
                        }
                    )

    summary = _compute_metrics_from_pairs(pairs)
    mean_time = float(np.mean(timings)) if timings else 0.0
    return summary, cue_records, round(mean_time, 3)


def main() -> None:
    gt_data = json.loads(GT_PATH.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}

    # 1. CAD-only vs Verified Physical Reference (full 5 images + split TC1 dev vs TC2 held-out)
    for mode_name, use_ref in [("hybrid_cad_only", False), ("hybrid_verified_ref", True)]:
        cfg = InspectionConfig(use_verified_reference=use_ref)
        summary_all, cues, mean_s = run_eval_pass(gt_data, cfg)
        tc1_imgs = {k for k in gt_data["images"] if k.startswith("TestCase1/")}
        tc2_imgs = {k for k in gt_data["images"] if k.startswith("TestCase2/")}
        summary_tc1, _, _ = run_eval_pass(gt_data, cfg, case_filter=tc1_imgs)
        summary_tc2, _, _ = run_eval_pass(gt_data, cfg, case_filter=tc2_imgs)
        results[mode_name] = {
            "overall": summary_all,
            "testcase1_dev": summary_tc1,
            "testcase2_heldout": summary_tc2,
            "mean_time_sec": mean_s,
        }
        if mode_name == "hybrid_verified_ref":
            # Single-cue ablation on reliable visible fasteners/washers
            reliable_cues = [r for r in cues if r["gt"] in ("PRESENT", "ABSENT")]
            cue_ablation = {}
            for cue_key in [
                "ssim",
                "edge_correspondence",
                "grad_orient_sim",
                "contour_shape_sim",
                "template_match_ncc",
                "local_feature_sim",
                "texture_appearance",
                "cad_only_score",
                "detection_score",
            ]:
                vals_p = [r[cue_key] for r in reliable_cues if r["gt"] == "PRESENT" and cue_key in r]
                vals_a = [r[cue_key] for r in reliable_cues if r["gt"] == "ABSENT" and cue_key in r]
                # Evaluate simple 0.50 split accuracy for fair cue comparison
                correct_05 = sum(1 for v in vals_p if v >= 0.50) + sum(1 for v in vals_a if v < 0.50)
                cue_ablation[cue_key] = {
                    "present_mean": round(float(np.mean(vals_p)), 4),
                    "present_min": round(float(np.min(vals_p)), 4),
                    "absent_mean": round(float(np.mean(vals_a)), 4),
                    "absent_max": round(float(np.max(vals_a)), 4),
                    "separation_gap": round(float(np.mean(vals_p) - np.mean(vals_a)), 4),
                    "accuracy_at_0.50": round(correct_05 / float(max(1, len(vals_p) + len(vals_a))), 4),
                }
            results["cue_ablation"] = cue_ablation

    # 2. Threshold sweep
    thresh_sweep = {}
    for p_th, a_th in [(0.50, 0.36), (0.56, 0.42), (0.62, 0.48)]:
        cfg = InspectionConfig(
            present_score_threshold=p_th,
            absent_score_threshold=a_th,
            use_verified_reference=True,
        )
        s, _, _ = run_eval_pass(gt_data, cfg)
        thresh_sweep[f"({p_th:.2f}, {a_th:.2f})"] = {
            "strict_accuracy": s["strict_accuracy"],
            "missing_recall": s["missing_recall"],
            "missing_precision": s["missing_precision"],
            "macro_f1": s["macro_f1"],
            "review_required_rate": s["review_required_rate"],
        }
    results["threshold_sweep"] = thresh_sweep

    # 3. Robustness stress tests on the 3 missing-part test images
    stress_imgs = {
        "TestCase1/BG_00_TestImage.png",
        "TestCase1/BG_00_TestImage3.png",
        "TestCase2/BG_00.png",
    }
    stress_results = {}
    for pert in ["none", "bright_+30", "bright_-30", "noise_12", "noise_24", "shift_15_12", "rot_1.5deg"]:
        cfg = InspectionConfig(use_verified_reference=True)
        s, _, t_s = run_eval_pass(gt_data, cfg, perturbation=pert, case_filter=stress_imgs)
        stress_results[pert] = {
            "strict_accuracy": s["strict_accuracy"],
            "missing_recall": s["missing_recall"],
            "missing_precision": s["missing_precision"],
            "macro_f1": s["macro_f1"],
            "review_required_rate": s["review_required_rate"],
            "mean_time_sec": t_s,
            "errors": s["errors_and_uncertain_outcomes"],
        }
    results["robustness_stress_tests"] = stress_results

    out_path = PROJECT_ROOT / "results" / "qa_evaluation_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

