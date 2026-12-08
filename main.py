"""CLI entrypoint for running the VizExperts CAD vs. Physical Inspection pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from src.config import DEFAULT_PROJECT_ROOT, InspectionConfig
from src.data_loader import DatasetError, TestCaseDescriptor, discover_test_cases, load_inspection_sample
from src.mask_parser import ParsedMaskBundle, extract_cad_component_crops, parse_component_masks
from src.part_detector import (
    InspectionResult,
    VerifiedPhysicalReference,
    build_verified_physical_reference,
    detect_components,
)
from src.preprocessing import preprocess_pair
from src.registration import RegistrationResult, align_cad_to_physical
from src.report_generator import (
    save_batch_summary,
    save_component_extraction_markdown_report,
    save_component_extraction_outputs,
    save_inspection_reports,
    save_registration_outputs,
    save_registration_quality_markdown_report,
)
from src.visualizer import (
    render_cad_extraction_map,
    render_extracted_components_grid,
    render_inspection_overlay,
    render_registration_visualizations,
)


def run_cad_extraction_for_case(
    descriptor: TestCaseDescriptor,
    cfg: InspectionConfig,
) -> tuple[tuple[int, int], ParsedMaskBundle, dict[str, Path]]:
    """Run Phase 3 CAD component extraction for one test case and save artifacts."""
    loaded = load_inspection_sample(descriptor, descriptor.physical_paths[0], config=cfg)
    mask_bundle = parse_component_masks(loaded.mask_rgb, loaded.components, config=cfg)
    crops = extract_cad_component_crops(loaded.cad_rgb, mask_bundle)
    ext_map = render_cad_extraction_map(loaded.cad_rgb, mask_bundle, case_id=loaded.case_id)
    ext_grid = render_extracted_components_grid(crops, mask_bundle, case_id=loaded.case_id)
    saved = save_component_extraction_outputs(
        case_id=loaded.case_id,
        cad_rgb=loaded.cad_rgb,
        mask_bundle=mask_bundle,
        crops=crops,
        extraction_map_img=ext_map,
        extraction_grid_img=ext_grid,
        output_dir=cfg.output_dir,
        save_individual_crops=True,
    )
    return loaded.resolution, mask_bundle, saved


def run_single_sample(
    sample_loader_args: tuple,
    cfg: InspectionConfig,
    save_outputs: bool = True,
    verified_reference: VerifiedPhysicalReference | None = None,
) -> tuple[InspectionResult, Path | None, RegistrationResult]:
    """Execute the full inspection & registration pipeline on a single physical test sample."""
    descriptor, phys_path = sample_loader_args
    loaded = load_inspection_sample(descriptor, phys_path, config=cfg)
    mask_bundle = parse_component_masks(loaded.mask_rgb, loaded.components, config=cfg)
    prep = preprocess_pair(loaded.cad_rgb, loaded.physical_rgb, mask_bundle, config=cfg)
    reg = align_cad_to_physical(prep, config=cfg)
    result = detect_components(
        case_id=loaded.case_id,
        sample_name=loaded.sample_name,
        prep=prep,
        mask_bundle=mask_bundle,
        registration=reg,
        config=cfg,
        warnings=loaded.warnings,
        verified_reference=verified_reference,
    )

    out_img_path = None
    if save_outputs:
        reg_vis = render_registration_visualizations(
            prep, reg, case_id=loaded.case_id, sample_name=loaded.sample_name
        )
        save_registration_outputs(
            case_id=loaded.case_id,
            sample_name=loaded.sample_name,
            cad_rgb=loaded.cad_rgb,
            physical_rgb=loaded.physical_rgb,
            reg=reg,
            vis_dict=reg_vis,
            output_dir=cfg.output_dir,
        )

        real_vis, cad_vis, board = render_inspection_overlay(
            loaded.cad_rgb, loaded.physical_rgb, mask_bundle, result, config=cfg
        )
        sample_out = cfg.output_dir / result.case_id / result.sample_name
        sample_out.mkdir(parents=True, exist_ok=True)
        out_img_path = sample_out / "comparison.png"
        Image.fromarray(board).save(out_img_path)
        Image.fromarray(real_vis).save(sample_out / "real_annotated.png")
        Image.fromarray(cad_vis).save(sample_out / "cad_annotated.png")
        save_inspection_reports(result, cfg.output_dir)

    return result, out_img_path, reg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VizExperts CAD vs. Physical Assembly Inspection CLI"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "dataset",
        help="Path to the dataset root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "results",
        help="Directory where annotated images and JSON/CSV reports will be saved.",
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Optional filter to run only a specific case_id (e.g., TestCase1 or TestCase2).",
    )
    parser.add_argument(
        "--present-thresh",
        type=float,
        default=0.56,
        help="Confidence score threshold for classifying a component as Present.",
    )
    parser.add_argument(
        "--absent-thresh",
        type=float,
        default=0.42,
        help="Confidence score threshold below which a component is classified as Absent.",
    )
    parser.add_argument(
        "--no-registration",
        action="store_true",
        help="Force pre_aligned identity mode (disable non-identity warping).",
    )
    parser.add_argument(
        "--reg-mode",
        type=str,
        default="auto",
        choices=["auto", "pre_aligned", "ecc", "edge_based", "sift_ransac", "orb_ransac"],
        help="Registration mode.",
    )
    parser.add_argument(
        "--no-ref",
        action="store_true",
        help="Disable verified physical reference baseline (pure CAD-to-real mode).",
    )
    parser.add_argument(
        "--use-dinov2",
        action="store_true",
        help="Enable optional pretrained DINOv2 embedding similarity cue (requires torch).",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only run CAD component extraction & reporting without physical inspection.",
    )
    parser.add_argument(
        "--register-only",
        action="store_true",
        help="Run preprocessing & registration evaluation across all 5 images and save under results/registration/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reg_mode = "pre_aligned" if args.no_registration else args.reg_mode
    cfg = InspectionConfig(
        dataset_dir=args.dataset,
        output_dir=args.output,
        present_score_threshold=args.present_thresh,
        absent_score_threshold=args.absent_thresh,
        enable_registration=not args.no_registration,
        registration_mode=reg_mode,
        use_verified_reference=not args.no_ref,
        use_dinov2=args.use_dinov2,
    )

    try:
        descriptors = discover_test_cases(cfg.dataset_dir, config=cfg, strict=True)
    except DatasetError as exc:
        print(f"[ERROR] {exc}")
        return 1

    if args.case:
        descriptors = [d for d in descriptors if d.case_id.lower() == args.case.lower()]
        if not descriptors:
            print(f"[ERROR] No test case matching '{args.case}' found.")
            return 1

    case_bundles: list[tuple[str, tuple[int, int], ParsedMaskBundle]] = []
    for desc in descriptors:
        print(f"Extracting CAD components for {desc.case_id} ...")
        res_wh, mb, saved_ext = run_cad_extraction_for_case(desc, cfg)
        case_bundles.append((desc.case_id, res_wh, mb))
        print(
            f"  -> Listed={len(mb.components)}, VISIBLE={len(mb.visible_components)}, "
            f"NOT_VISIBLE={len(mb.non_visible_components)} | Map: {saved_ext['map_image']}"
        )

    save_component_extraction_markdown_report(
        case_bundles,
        report_paths=[
            cfg.output_dir / "COMPONENT_EXTRACTION_REPORT.md",
            DEFAULT_PROJECT_ROOT / "docs" / "COMPONENT_EXTRACTION_REPORT.md",
        ],
    )

    if args.extract_only:
        print("\nComponent extraction completed (--extract-only).")
        return 0

    if args.register_only:
        reg_records: list[tuple[str, str, tuple[int, int], RegistrationResult]] = []
        for desc in descriptors:
            for phys_path in desc.physical_paths:
                print(f"Registering {desc.case_id} / {phys_path.name} ...")
                loaded = load_inspection_sample(desc, phys_path, config=cfg)
                mb = parse_component_masks(loaded.mask_rgb, loaded.components, config=cfg)
                prep = preprocess_pair(loaded.cad_rgb, loaded.physical_rgb, mb, config=cfg)
                reg = align_cad_to_physical(prep, config=cfg)
                vis = render_registration_visualizations(prep, reg, loaded.case_id, loaded.sample_name)
                save_registration_outputs(
                    loaded.case_id, loaded.sample_name, loaded.cad_rgb, loaded.physical_rgb, reg, vis, cfg.output_dir
                )
                reg_records.append((loaded.case_id, loaded.sample_name, loaded.resolution, reg))
                print(f"  -> {reg.note}")

        reg_csv = save_registration_quality_markdown_report(
            reg_records,
            cfg.output_dir,
            report_paths=[
                cfg.output_dir / "registration" / "REGISTRATION_QUALITY_REPORT.md",
                DEFAULT_PROJECT_ROOT / "docs" / "REGISTRATION_QUALITY_REPORT.md",
            ],
        )
        print(f"\nRegistration summary written to: {reg_csv}")
        return 0

    all_results: list[InspectionResult] = []
    reg_records_full: list[tuple[str, str, tuple[int, int], RegistrationResult]] = []
    for desc in descriptors:
        verified_ref: VerifiedPhysicalReference | None = None
        if cfg.use_verified_reference and len(desc.physical_paths) > 1:
            ref_path = desc.physical_paths[0]
            ref_loaded = load_inspection_sample(desc, ref_path, config=cfg)
            ref_mb = parse_component_masks(ref_loaded.mask_rgb, ref_loaded.components, config=cfg)
            ref_prep = preprocess_pair(ref_loaded.cad_rgb, ref_loaded.physical_rgb, ref_mb, config=cfg)
            ref_reg = align_cad_to_physical(ref_prep, config=cfg)
            verified_ref = build_verified_physical_reference(
                ref_loaded.case_id, ref_loaded.sample_name, ref_prep, ref_mb, ref_reg, cfg
            )
            print(
                f"Verified physical reference '{ref_path.name}' for {desc.case_id}: "
                f"{len(verified_ref.verified_stencil_values)}/{len(ref_mb.visible_components)} "
                f"visible parts verified PRESENT."
            )

        for phys_path in desc.physical_paths:
            use_ref_for_sample = (
                verified_ref
                if (verified_ref is not None and phys_path != desc.physical_paths[0])
                else None
            )
            print(f"Inspecting {desc.case_id} / {phys_path.name} (ref={'YES' if use_ref_for_sample else 'CAD-only'}) ...")
            res, comp_img, reg = run_single_sample(
                (desc, phys_path), cfg, save_outputs=True, verified_reference=use_ref_for_sample
            )
            all_results.append(res)
            reg_records_full.append((res.case_id, res.sample_name, res.resolution, reg))
            c = res.summary_counts
            print(
                f"  -> PRESENT={c['PRESENT']}, ABSENT={c['ABSENT']}, "
                f"REVIEW_REQUIRED={c['REVIEW_REQUIRED']}, NOT_VISIBLE={c['NOT_VISIBLE']} "
                f"| Reg={reg.selected_method} ({reg.quality_status}) | Saved: {comp_img}"
            )
            if res.warnings:
                for w in res.warnings:
                    print(f"  [WARN] {w}")

    save_registration_quality_markdown_report(
        reg_records_full,
        cfg.output_dir,
        report_paths=[
            cfg.output_dir / "registration" / "REGISTRATION_QUALITY_REPORT.md",
            DEFAULT_PROJECT_ROOT / "docs" / "REGISTRATION_QUALITY_REPORT.md",
        ],
    )
    summary_csv = save_batch_summary(all_results, cfg.output_dir)
    print(f"\nBatch summary written to: {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

