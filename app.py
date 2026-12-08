"""VisionInspect AI — Intelligent CAD Assembly Verification Dashboard."""

from __future__ import annotations

import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import DEFAULT_PROJECT_ROOT, InspectionConfig
from src.data_loader import (
    DatasetError,
    ResolutionMismatchError,
    TestCaseDescriptor,
    discover_test_cases,
    load_inspection_sample,
    load_metadata,
    load_rgb_image,
)
from src.mask_parser import (
    ParsedMaskBundle,
    extract_cad_component_crops,
    parse_component_masks,
)
from src.part_detector import (
    InspectionResult,
    VerifiedPhysicalReference,
    build_verified_physical_reference,
    detect_components,
)
from src.preprocessing import PreprocessedPair, preprocess_pair
from src.registration import RegistrationResult, align_cad_to_physical
from src.report_generator import (
    extracted_components_to_dataframe,
    inspection_to_dataframe,
    inspection_to_dict,
)
from src.visualizer import (
    extract_component_zoom_views,
    render_cad_extraction_map,
    render_comparison_wipe,
    render_extracted_components_grid,
    render_inspection_overlay,
    render_registration_visualizations,
)


st.set_page_config(
    page_title="VisionInspect AI — Intelligent CAD Assembly Verification",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Precision industrial dark-theme CSS
st.markdown(
    """
    <style>
      .stApp {
        background-color: #070B14;
        color: #E2E8F0;
        font-family: 'Inter', 'Segoe UI', -apple-system, sans-serif;
      }
      .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.2rem;
        max-width: 1520px;
      }
      section[data-testid="stSidebar"] {
        background-color: #0C1322;
        border-right: 1px solid #1E293B;
      }
      section[data-testid="stSidebar"] h3 {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-top: 0.4rem;
      }
      .vi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        background: linear-gradient(110deg, #0F172A 0%, #131F38 60%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-left: 5px solid #10B981;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 16px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
      }
      .vi-title {
        font-size: 1.55rem;
        font-weight: 750;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.01em;
      }
      .vi-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-top: 4px;
      }
      .vi-verdict-pill {
        padding: 7px 14px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        white-space: nowrap;
      }
      .vi-verdict-pass { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid #059669; }
      .vi-verdict-fail { background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid #DC2626; }
      .vi-verdict-review { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid #D97706; }

      .vi-kpi {
        background: linear-gradient(180deg, #111827 0%, #0D1424 100%);
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 13px 16px;
        transition: border-color 0.2s ease;
      }
      .vi-kpi:hover {
        border-color: #334155;
      }
      .vi-kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 5px;
        font-weight: 600;
      }
      .vi-kpi-value {
        font-size: 1.70rem;
        font-weight: 750;
        line-height: 1.12;
        font-variant-numeric: tabular-nums;
      }
      .vi-section-card {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
      }
      .vi-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
      }
      .vi-present { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid #059669; }
      .vi-absent { background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid #DC2626; }
      .vi-review { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid #D97706; }
      .vi-nonvis { background: rgba(148, 163, 184, 0.14); color: #CBD5E1; border: 1px solid #475569; }

      .vi-alert-card {
        background-color: #111827;
        border: 1px solid #334155;
        border-radius: 9px;
        padding: 12px 15px;
        margin-bottom: 10px;
      }
      .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 2px;
      }
      .stTabs [data-baseweb="tab"] {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
        color: #94A3B8;
        font-weight: 600;
      }
      .stTabs [aria-selected="true"] {
        background-color: #16223B !important;
        border-color: #38BDF8 !important;
        color: #F8FAFC !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _image_to_png_bytes(rgb_arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="PNG")
    return buf.getvalue()


def _build_markdown_summary(result: InspectionResult, elapsed_sec: float) -> str:
    """Build a crisp downloadable Markdown summary report directly from InspectionResult."""
    c = result.summary_counts
    lines = [
        f"# VisionInspect AI — Inspection Report: {result.case_id} / {result.sample_name}",
        "",
        f"- **Resolution:** `{result.resolution[0]}×{result.resolution[1]}`",
        f"- **Mode:** `{'Verified Physical Ref (' + (result.reference_sample_name or '') + ')' if result.used_physical_reference else 'CAD-to-Real'}`",
        f"- **Registration:** `{result.registration.selected_method}` (`{result.registration.quality_status}`, corner shift `{result.registration.corner_shift_px:.1f} px`)",
        f"- **Processing Time:** `{elapsed_sec:.2f} s`",
        "",
        "## Summary Counts",
        f"- **Total Listed:** `{c['TOTAL']}` | **Visible:** `{c['VISIBLE']}` | **Non-Visible:** `{c['NOT_VISIBLE']}`",
        f"- **Present:** `{c['PRESENT']}` | **Absent (Missing):** `{c['ABSENT']}` | **Review Required:** `{c['REVIEW_REQUIRED']}`",
        "",
        "## Visible Component Predictions",
        "",
        "| Stencil ID | Component ID | Part Name | Category | Status | Heuristic Score | Shift (px) | Explanation |",
        "|---:|---|---|---|---|---:|---:|---|",
    ]
    for comp in result.components:
        if not comp.is_visible:
            continue
        lines.append(
            f"| {comp.stencil_value} | `{comp.unique_id}` | {comp.name} | {comp.category} | "
            f"**{comp.status}** | {comp.detection_score:.4f} | {comp.displacement_norm:.1f} | {comp.explanation} |"
        )
    return "\n".join(lines) + "\n"


@st.cache_data(show_spinner=False)
def _cached_discover_cases(dataset_dir_str: str) -> list[dict[str, Any]]:
    descs = discover_test_cases(Path(dataset_dir_str), strict=True)
    return [
        {
            "case_id": d.case_id,
            "case_dir": str(d.case_dir),
            "cad_path": str(d.cad_path),
            "mask_path": str(d.mask_path),
            "metadata_path": str(d.metadata_path),
            "physical_paths": [str(p) for p in d.physical_paths],
        }
        for d in descs
    ]


@st.cache_resource(show_spinner=False)
def _run_dataset_pipeline(
    case_dict: dict[str, Any],
    phys_path_str: str,
    present_thresh: float,
    absent_thresh: float,
    reg_mode: str,
    max_disp_ratio: float,
    use_verified_ref: bool,
    use_dinov2: bool,
) -> dict[str, Any]:
    """Execute full CV pipeline on a dataset item (cached by parameters)."""
    t0 = time.perf_counter()
    cfg = InspectionConfig(
        dataset_dir=Path(case_dict["case_dir"]),
        present_score_threshold=present_thresh,
        absent_score_threshold=absent_thresh,
        enable_registration=(reg_mode != "pre_aligned"),
        registration_mode=reg_mode,
        max_displacement_ratio=max_disp_ratio,
        use_verified_reference=use_verified_ref,
        use_dinov2=use_dinov2,
    )
    desc = TestCaseDescriptor(
        case_id=case_dict["case_id"],
        case_dir=Path(case_dict["case_dir"]),
        cad_path=Path(case_dict["cad_path"]),
        mask_path=Path(case_dict["mask_path"]),
        metadata_path=Path(case_dict["metadata_path"]),
        physical_paths=[Path(p) for p in case_dict["physical_paths"]],
    )
    phys_path = Path(phys_path_str)
    loaded = load_inspection_sample(desc, phys_path, config=cfg)
    mask_bundle = parse_component_masks(loaded.mask_rgb, loaded.components, config=cfg)
    prep = preprocess_pair(loaded.cad_rgb, loaded.physical_rgb, mask_bundle, config=cfg)
    reg = align_cad_to_physical(prep, config=cfg)

    verified_ref: VerifiedPhysicalReference | None = None
    if use_verified_ref and len(desc.physical_paths) > 1 and phys_path != desc.physical_paths[0]:
        ref_loaded = load_inspection_sample(desc, desc.physical_paths[0], config=cfg)
        ref_mb = parse_component_masks(ref_loaded.mask_rgb, ref_loaded.components, config=cfg)
        ref_prep = preprocess_pair(ref_loaded.cad_rgb, ref_loaded.physical_rgb, ref_mb, config=cfg)
        ref_reg = align_cad_to_physical(ref_prep, config=cfg)
        verified_ref = build_verified_physical_reference(
            ref_loaded.case_id, ref_loaded.sample_name, ref_prep, ref_mb, ref_reg, cfg
        )

    result = detect_components(
        case_id=loaded.case_id,
        sample_name=loaded.sample_name,
        prep=prep,
        mask_bundle=mask_bundle,
        registration=reg,
        config=cfg,
        warnings=loaded.warnings,
        verified_reference=verified_ref,
    )
    elapsed = time.perf_counter() - t0
    return {
        "cad_rgb": loaded.cad_rgb,
        "physical_rgb": loaded.physical_rgb,
        "mask_bundle": mask_bundle,
        "prep": prep,
        "reg": reg,
        "result": result,
        "cfg": cfg,
        "elapsed_sec": elapsed,
    }


def _run_custom_pipeline(
    cad_bytes: bytes | None,
    mask_bytes: bytes | None,
    json_bytes: bytes | None,
    phys_bytes: bytes,
    phys_filename: str,
    fallback_case_dict: dict[str, Any] | None,
    present_thresh: float,
    absent_thresh: float,
    reg_mode: str,
    max_disp_ratio: float,
    use_dinov2: bool,
) -> dict[str, Any]:
    """Run inspection on uploaded custom files using full loader validation."""
    t0 = time.perf_counter()
    cfg = InspectionConfig(
        present_score_threshold=present_thresh,
        absent_score_threshold=absent_thresh,
        enable_registration=(reg_mode != "pre_aligned"),
        registration_mode=reg_mode,
        max_displacement_ratio=max_disp_ratio,
        use_verified_reference=False,
        use_dinov2=use_dinov2,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        phys_p = tmp / phys_filename
        phys_p.write_bytes(phys_bytes)
        phys_rgb, phys_warn = load_rgb_image(phys_p)

        if cad_bytes is not None and mask_bytes is not None and json_bytes is not None:
            cad_p = tmp / "FG_00.png"
            mask_p = tmp / "Mask_00_00.bmp"
            json_p = tmp / "0000.json"
            cad_p.write_bytes(cad_bytes)
            mask_p.write_bytes(mask_bytes)
            json_p.write_bytes(json_bytes)
            cad_rgb, cad_warn = load_rgb_image(cad_p)
            mask_rgb, mask_warn = load_rgb_image(mask_p)
            _, components, meta_warn = load_metadata(json_p, expected_mask_filename=mask_p.name)
            case_label = "CustomUpload"
        elif fallback_case_dict is not None:
            cad_rgb, cad_warn = load_rgb_image(fallback_case_dict["cad_path"])
            mask_rgb, mask_warn = load_rgb_image(fallback_case_dict["mask_path"])
            _, components, meta_warn = load_metadata(
                fallback_case_dict["metadata_path"],
                expected_mask_filename=Path(fallback_case_dict["mask_path"]).name,
            )
            case_label = f"{fallback_case_dict['case_id']} (Custom Physical)"
        else:
            raise DatasetError("Missing CAD, mask, or JSON files for custom inspection.")

        if cad_rgb.shape[:2] != mask_rgb.shape[:2]:
            raise ResolutionMismatchError(
                f"CAD resolution {cad_rgb.shape[1]}x{cad_rgb.shape[0]} does not match "
                f"mask resolution {mask_rgb.shape[1]}x{mask_rgb.shape[0]}."
            )
        if cad_rgb.shape[:2] != phys_rgb.shape[:2]:
            raise ResolutionMismatchError(
                f"Uploaded physical image resolution {phys_rgb.shape[1]}x{phys_rgb.shape[0]} "
                f"does not match CAD resolution {cad_rgb.shape[1]}x{cad_rgb.shape[0]}."
            )

    mask_bundle = parse_component_masks(mask_rgb, components, config=cfg)
    prep = preprocess_pair(cad_rgb, phys_rgb, mask_bundle, config=cfg)
    reg = align_cad_to_physical(prep, config=cfg)
    result = detect_components(
        case_id=case_label,
        sample_name=Path(phys_filename).stem,
        prep=prep,
        mask_bundle=mask_bundle,
        registration=reg,
        config=cfg,
        warnings=cad_warn + mask_warn + phys_warn + meta_warn,
        verified_reference=None,
    )
    elapsed = time.perf_counter() - t0
    return {
        "cad_rgb": cad_rgb,
        "physical_rgb": phys_rgb,
        "mask_bundle": mask_bundle,
        "prep": prep,
        "reg": reg,
        "result": result,
        "cfg": cfg,
        "elapsed_sec": elapsed,
    }


def _render_analytics_charts(
    result: InspectionResult,
    present_thresh: float,
    absent_thresh: float,
) -> tuple[plt.Figure, plt.Figure]:
    """Render dark-themed Matplotlib charts for status distribution and component scores."""
    plt.rcParams.update(
        {
            "axes.facecolor": "#0F172A",
            "figure.facecolor": "#070B14",
            "text.color": "#F1F5F9",
            "axes.labelcolor": "#CBD5E1",
            "xtick.color": "#94A3B8",
            "ytick.color": "#CBD5E1",
            "axes.edgecolor": "#334155",
        }
    )

    counts = result.summary_counts
    labels = ["PRESENT", "ABSENT", "REVIEW_REQUIRED", "NOT_VISIBLE"]
    vals = [counts[k] for k in labels]
    colors = ["#10B981", "#EF4444", "#F59E0B", "#64748B"]

    fig_dist, ax1 = plt.subplots(figsize=(6.0, 4.3))
    bars = ax1.bar(labels, vals, color=colors, edgecolor="#1E293B", width=0.56)
    ax1.set_title("Component Status Distribution", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Component Count")
    ax1.set_ylim(0, max(vals) * 1.18 + 1)
    ax1.grid(axis="y", color="#1E293B", linestyle="--", alpha=0.7)
    ax1.set_axisbelow(True)
    for bar, v in zip(bars, vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.35,
            str(v),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#F8FAFC",
        )
    ax1.tick_params(axis="x", labelsize=8.3)
    fig_dist.tight_layout()

    vis = sorted(
        [c for c in result.components if c.is_visible],
        key=lambda c: c.detection_score,
    )
    fig_scores, ax2 = plt.subplots(figsize=(7.6, max(4.3, 0.36 * len(vis) + 1.2)))
    if vis:
        y_labels = [f"#{c.stencil_value} {c.name[:28]}" for c in vis]
        scores = [c.detection_score for c in vis]
        bar_cols = [
            "#10B981"
            if c.status == "PRESENT"
            else ("#EF4444" if c.status == "ABSENT" else "#F59E0B")
            for c in vis
        ]
        ax2.barh(y_labels, scores, color=bar_cols, edgecolor="#1E293B", height=0.66)
        ax2.axvline(present_thresh, color="#10B981", linestyle="--", linewidth=1.4, label=f"Present ({present_thresh:.2f})")
        ax2.axvline(absent_thresh, color="#EF4444", linestyle="--", linewidth=1.4, label=f"Absent ({absent_thresh:.2f})")
        ax2.set_xlim(0.0, 1.05)
        ax2.set_xlabel("Heuristic Detection Score [0, 1]")
        ax2.set_title("Visible Component Scores vs. Thresholds", fontsize=11.5, fontweight="bold", pad=12)
        ax2.legend(loc="lower right", facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)
        ax2.grid(axis="x", color="#1E293B", linestyle="--", alpha=0.7)
        ax2.set_axisbelow(True)
    else:
        ax2.text(0.5, 0.5, "No visible components", ha="center", va="center")
    fig_scores.tight_layout()

    return fig_dist, fig_scores


@st.cache_data(show_spinner=False)
def _load_static_doc_bytes(rel_path: str) -> bytes | None:
    p = DEFAULT_PROJECT_ROOT / rel_path
    return p.read_bytes() if p.is_file() else None


def _reset_state() -> None:
    for key in [
        "inspection_payload",
        "uploader_nonce",
        "present_thresh",
        "absent_thresh",
        "reg_mode",
        "max_disp_ratio",
        "use_verified_ref",
        "use_dinov2",
        "show_seg",
        "show_bbox",
        "show_labels",
        "inspected_comp_uid",
        "highlight_selected_reticle",
    ]:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state["uploader_nonce"] = int(time.time())


if "uploader_nonce" not in st.session_state:
    st.session_state["uploader_nonce"] = 0

# Sidebar Controls
st.sidebar.markdown("### 1. Input Source")
input_mode = st.sidebar.radio(
    "Inspection Mode",
    options=[
        "Dataset Test Case",
        "Custom Physical Image",
        "Full Custom CAD + Physical",
    ],
    index=0,
)

dataset_dir_str = str(DEFAULT_PROJECT_ROOT / "dataset")
cases_meta: list[dict[str, Any]] = []
dataset_err: str | None = None
if input_mode != "Full Custom CAD + Physical":
    try:
        cases_meta = _cached_discover_cases(dataset_dir_str)
    except DatasetError as exc:
        dataset_err = str(exc)

selected_case_dict: dict[str, Any] | None = None
selected_phys_str: str | None = None
up_phys = None
up_cad = None
up_mask = None
up_json = None

nonce = st.session_state["uploader_nonce"]

if input_mode == "Dataset Test Case":
    if dataset_err:
        st.sidebar.error(dataset_err)
    else:
        case_map = {c["case_id"]: c for c in cases_meta}
        sel_cid = st.sidebar.selectbox("Test Case", list(case_map.keys()))
        selected_case_dict = case_map[sel_cid]
        phys_map = {Path(p).name: p for p in selected_case_dict["physical_paths"]}
        sel_pname = st.sidebar.selectbox("Physical Image", list(phys_map.keys()))
        selected_phys_str = phys_map[sel_pname]

elif input_mode == "Custom Physical Image":
    if dataset_err:
        st.sidebar.error(dataset_err)
    else:
        case_map = {c["case_id"]: c for c in cases_meta}
        sel_cid = st.sidebar.selectbox("Reference CAD Test Case", list(case_map.keys()))
        selected_case_dict = case_map[sel_cid]
    up_phys = st.sidebar.file_uploader(
        "Upload Physical Assembly Image",
        type=["png", "jpg", "jpeg", "bmp"],
        key=f"phys_only_{nonce}",
    )

else:
    up_cad = st.sidebar.file_uploader("Upload CAD Render (FG_00.png)", type=["png", "jpg", "jpeg"], key=f"cad_{nonce}")
    up_mask = st.sidebar.file_uploader("Upload Component Mask (Mask_00_00.bmp)", type=["bmp", "png"], key=f"mask_{nonce}")
    up_json = st.sidebar.file_uploader("Upload Metadata JSON (0000.json)", type=["json"], key=f"json_{nonce}")
    up_phys = st.sidebar.file_uploader("Upload Physical Image (BG_00.png)", type=["png", "jpg", "jpeg", "bmp"], key=f"phys_full_{nonce}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Detection & Alignment Thresholds")
present_thresh = st.sidebar.slider(
    "Present Threshold", min_value=0.30, max_value=0.85, value=0.56, step=0.02, key="present_thresh"
)
absent_thresh = st.sidebar.slider(
    "Absent Threshold", min_value=0.10, max_value=0.60, value=0.42, step=0.02, key="absent_thresh"
)
reg_mode = st.sidebar.selectbox(
    "Registration Mode",
    options=["auto", "pre_aligned", "ecc", "edge_based", "sift_ransac", "orb_ransac"],
    index=0,
    key="reg_mode",
)
max_disp_ratio = st.sidebar.slider(
    "Max Displacement Ratio", min_value=0.005, max_value=0.04, value=0.015, step=0.002, format="%.3f", key="max_disp_ratio"
)
use_verified_ref = st.sidebar.checkbox("Use Verified Physical Reference", value=True, key="use_verified_ref")
use_dinov2 = st.sidebar.checkbox("Optional DINOv2 Cue (requires torch)", value=False, key="use_dinov2")

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Visual Overlay Toggles")
show_seg = st.sidebar.checkbox("Show Segmentation Overlay", value=True, key="show_seg")
show_bbox = st.sidebar.checkbox("Show Bounding Boxes", value=True, key="show_bbox")
show_labels = st.sidebar.checkbox("Show Component Names & IDs", value=True, key="show_labels")
highlight_reticle = st.sidebar.checkbox(
    "Highlight Selected Component Reticle", value=True, key="highlight_selected_reticle"
)

st.sidebar.markdown("---")
btn_col1, btn_col2 = st.sidebar.columns(2)
run_clicked = btn_col1.button("▶ Run Inspection", type="primary", width="stretch")
if btn_col2.button("↺ Reset", width="stretch"):
    _reset_state()
    st.rerun()

if absent_thresh > present_thresh:
    st.error(
        f"Configuration Error: Absent Threshold ({absent_thresh:.2f}) cannot exceed "
        f"Present Threshold ({present_thresh:.2f}). Lower Absent Threshold or raise Present Threshold."
    )
    st.stop()

# Trigger inspection automatically on first load (in Dataset mode) or when Run Inspection is clicked
should_run = run_clicked or (
    "inspection_payload" not in st.session_state and input_mode == "Dataset Test Case" and selected_phys_str is not None
)

if should_run:
    with st.status("Executing VisionInspect AI computer vision pipeline...", expanded=False) as status_box:
        try:
            if input_mode == "Dataset Test Case":
                if selected_case_dict is None or selected_phys_str is None:
                    raise DatasetError("No valid dataset test case selected.")
                status_box.write("Loading CAD render, Red-channel stencil mask, JSON mapping & physical frame...")
                payload_out = _run_dataset_pipeline(
                    selected_case_dict,
                    selected_phys_str,
                    present_thresh,
                    absent_thresh,
                    reg_mode,
                    max_disp_ratio,
                    use_verified_ref,
                    use_dinov2,
                )
            elif input_mode == "Custom Physical Image":
                if up_phys is None:
                    status_box.update(label="Waiting for physical image upload", state="error")
                    st.warning("Please upload a physical assembly image in the sidebar, then click **▶ Run Inspection**.")
                    st.stop()
                status_box.write("Validating uploaded physical image against reference CAD dimensions...")
                payload_out = _run_custom_pipeline(
                    cad_bytes=None,
                    mask_bytes=None,
                    json_bytes=None,
                    phys_bytes=up_phys.getvalue(),
                    phys_filename=up_phys.name,
                    fallback_case_dict=selected_case_dict,
                    present_thresh=present_thresh,
                    absent_thresh=absent_thresh,
                    reg_mode=reg_mode,
                    max_disp_ratio=max_disp_ratio,
                    use_dinov2=use_dinov2,
                )
            else:
                if not all([up_cad, up_mask, up_json, up_phys]):
                    status_box.update(label="Waiting for all four custom files", state="error")
                    st.warning("Please upload CAD, Mask, JSON, and Physical files in the sidebar, then click **▶ Run Inspection**.")
                    st.stop()
                status_box.write("Validating uploaded CAD, mask, JSON schema & physical image...")
                payload_out = _run_custom_pipeline(
                    cad_bytes=up_cad.getvalue(),
                    mask_bytes=up_mask.getvalue(),
                    json_bytes=up_json.getvalue(),
                    phys_bytes=up_phys.getvalue(),
                    phys_filename=up_phys.name,
                    fallback_case_dict=None,
                    present_thresh=present_thresh,
                    absent_thresh=absent_thresh,
                    reg_mode=reg_mode,
                    max_disp_ratio=max_disp_ratio,
                    use_dinov2=use_dinov2,
                )
            st.session_state["inspection_payload"] = payload_out
            # Default inspected component focus to first missing or review-required part if any
            vis_comps = [c for c in payload_out["result"].components if c.is_visible]
            vis_sorted = sorted(
                vis_comps,
                key=lambda c: (0 if c.status == "ABSENT" else (1 if c.status == "REVIEW_REQUIRED" else 2), -c.pixel_area),
            )
            if vis_sorted:
                st.session_state["inspected_comp_uid"] = vis_sorted[0].unique_id
            status_box.update(
                label=f"Inspection completed in {payload_out['elapsed_sec']:.2f} s",
                state="complete",
            )
        except DatasetError as exc:
            status_box.update(label="Input validation failed", state="error")
            st.error(f"Inspection aborted due to input validation error: {exc}")
            st.stop()
        except Exception as exc:
            status_box.update(label="Inspection pipeline error", state="error")
            st.error(f"Unexpected inspection error: {exc}")
            st.stop()

payload = st.session_state.get("inspection_payload")
if payload is None:
    st.info("Select or upload inputs in the sidebar and click **▶ Run Inspection** to start.")
    st.stop()

cad_rgb: np.ndarray = payload["cad_rgb"]
physical_rgb: np.ndarray = payload["physical_rgb"]
mask_bundle: ParsedMaskBundle = payload["mask_bundle"]
prep: PreprocessedPair = payload["prep"]
reg: RegistrationResult = payload["reg"]
result: InspectionResult = payload["result"]
cfg: InspectionConfig = payload["cfg"]
elapsed_sec: float = payload["elapsed_sec"]
counts = result.summary_counts

# Assembly-level status badge derived strictly from actual backend predictions
if counts["ABSENT"] > 0:
    verdict_cls = "vi-verdict-fail"
    verdict_txt = f"ATTENTION: {counts['ABSENT']} MISSING"
    accent_border = "#EF4444"
elif counts["REVIEW_REQUIRED"] > 0 or reg.needs_manual_review:
    verdict_cls = "vi-verdict-review"
    verdict_txt = f"REVIEW REQUIRED ({counts['REVIEW_REQUIRED']})"
    accent_border = "#F59E0B"
else:
    verdict_cls = "vi-verdict-pass"
    verdict_txt = f"ALL VISIBLE PRESENT ({counts['PRESENT']}/{counts['VISIBLE']})"
    accent_border = "#10B981"

# Industrial Header Banner
st.markdown(
    f"""
    <div class="vi-header" style="border-left-color: {accent_border};">
      <div>
        <div class="vi-title">⚙️ VisionInspect AI — Intelligent CAD Assembly Verification</div>
        <div class="vi-subtitle">
          Automated CAD-to-Physical Component Presence Detection, Stencil Extraction &amp; Alignment Diagnostics
        </div>
      </div>
      <div class="vi-verdict-pill {verdict_cls}">{verdict_txt}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Warnings banner
if result.warnings:
    for w in result.warnings:
        st.warning(w)
if reg.needs_manual_review:
    st.warning(f"Registration manual review flagged: {reg.note}")

# Dashboard Summary KPIs
k1, k2, k3, k4, k5, k6 = st.columns(6)
kpis = [
    (k1, "Total Listed", str(counts["TOTAL"]), "#F8FAFC"),
    (k2, "Present", str(counts["PRESENT"]), "#10B981"),
    (k3, "Missing (Absent)", str(counts["ABSENT"]), "#EF4444"),
    (k4, "Review Required", str(counts["REVIEW_REQUIRED"]), "#F59E0B"),
    (k5, "Non-Visible (Occluded)", str(counts["NOT_VISIBLE"]), "#94A3B8"),
    (k6, "Processing Time", f"{elapsed_sec:.2f} s", "#38BDF8"),
]
for col, lbl, val, accent in kpis:
    col.markdown(
        f"""
        <div class="vi-kpi">
          <div class="vi-kpi-label">{lbl}</div>
          <div class="vi-kpi-value" style="color: {accent};">{val}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")
ref_badge = (
    f"Verified Physical Ref: `{result.reference_sample_name}`"
    if result.used_physical_reference
    else "Mode: `CAD-to-Real`"
)
st.caption(
    f"Sample: `{result.case_id} / {result.sample_name}` ({result.resolution[0]}×{result.resolution[1]})  |  "
    f"{ref_badge}  |  Registration: `{reg.selected_method}` (`{reg.quality_status}`, shift `{reg.corner_shift_px:.1f} px`)"
)

# Ordered list of visible components for interactive selection (flagged parts prioritized first)
visible_comps = sorted(
    [c for c in result.components if c.is_visible],
    key=lambda c: (0 if c.status == "ABSENT" else (1 if c.status == "REVIEW_REQUIRED" else 2), c.stencil_value),
)
comp_by_uid = {c.unique_id: c for c in visible_comps}

if visible_comps:
    cur_uid = st.session_state.get("inspected_comp_uid")
    if cur_uid not in comp_by_uid:
        st.session_state["inspected_comp_uid"] = visible_comps[0].unique_id
else:
    st.session_state["inspected_comp_uid"] = None

active_highlight_uid = st.session_state.get("inspected_comp_uid") if highlight_reticle else None

# Render full-frame overlays (reacting immediately to toggles and active reticle)
real_vis, cad_vis, board_vis = render_inspection_overlay(
    cad_rgb=cad_rgb,
    physical_rgb=physical_rgb,
    mask_bundle=mask_bundle,
    inspection=result,
    config=cfg,
    show_segmentation=show_seg,
    show_bboxes=show_bbox,
    show_labels=show_labels,
    highlight_unique_id=active_highlight_uid,
)

# Actionable Summary Strip for Flagged Missing / Displaced Parts
flagged_parts = [c for c in visible_comps if c.status in ("ABSENT", "REVIEW_REQUIRED")]
if flagged_parts:
    chips = " &nbsp;•&nbsp; ".join(
        f"<span class='vi-badge {'vi-absent' if c.status == 'ABSENT' else 'vi-review'}'>{c.status}</span> "
        f"<strong>#{c.stencil_value} {c.name}</strong> (<code>{c.detection_score:.2f}</code>)"
        for c in flagged_parts
    )
    st.markdown(
        f"<div class='vi-alert-card' style='border-left:4px solid #EF4444;'>"
        f"<div style='font-size:0.78rem; color:#94A3B8; text-transform:uppercase; margin-bottom:5px; font-weight:700;'>"
        f"Inspection Action Items ({len(flagged_parts)})</div>{chips}</div>",
        unsafe_allow_html=True,
    )

(
    tab_compare,
    tab_table,
    tab_analytics,
    tab_masks,
    tab_reg,
    tab_arch,
    tab_about,
) = st.tabs(
    [
        "🔍 Visual Inspection & Zoom",
        "📋 Detailed Table",
        "📊 Analytics & Summary",
        "🧩 CAD Masks",
        "📐 Registration",
        "🏗️ System Architecture (PS2)",
        "ℹ️ About Project",
    ]
)

with tab_compare:
    ctrl1, ctrl2 = st.columns([1.4, 1.0])
    view_style = ctrl1.radio(
        "Comparison Mode",
        options=[
            "4-Panel Comparison Grid",
            "Interactive Wipe Slider (CAD ↔ Physical)",
            "Combined Side-by-Side Board",
        ],
        horizontal=True,
    )
    if view_style == "Interactive Wipe Slider (CAD ↔ Physical)":
        wipe_pct = ctrl2.slider(
            "Wipe Split (% Aligned Physical on Left vs. CAD on Right)",
            min_value=0,
            max_value=100,
            value=50,
            step=2,
        )
        wipe_img = render_comparison_wipe(
            real_vis, cad_vis, split_ratio=wipe_pct / 100.0, registration=reg
        )
        st.image(wipe_img, caption=f"Interactive Wipe Comparison ({wipe_pct}% Physical / {100 - wipe_pct}% CAD)", width="stretch")
    elif view_style == "4-Panel Comparison Grid":
        r1c1, r1c2 = st.columns(2)
        r1c1.image(cad_rgb, caption="Original CAD Render (FG_00)", width="stretch")
        r1c2.image(physical_rgb, caption="Original Physical Image", width="stretch")
        r2c1, r2c2 = st.columns(2)
        r2c1.image(cad_vis, caption="Annotated CAD Reference (Green=Present, Red=Absent, Amber=Review)", width="stretch")
        r2c2.image(real_vis, caption="Annotated Physical Verification", width="stretch")
    else:
        st.image(board_vis, caption="Combined Inspection Output Board", width="stretch")

    st.markdown("---")
    st.markdown("#### 🔎 Interactive Component Inspector & Hi-Res Zoom Loupe")
    if visible_comps:
        sel_col1, sel_col2 = st.columns([2.0, 1.0])
        option_uids = [c.unique_id for c in visible_comps]

        def _fmt_comp(uid: str) -> str:
            c = comp_by_uid[uid]
            return f"[{c.status}] #{c.stencil_value} {c.name}  (score={c.detection_score:.3f})"

        chosen_uid = sel_col1.selectbox(
            "Select Component to Inspect & Zoom",
            options=option_uids,
            format_func=_fmt_comp,
            key="inspected_comp_uid",
        )
        zoom_pad = sel_col2.slider(
            "Zoom Context Margin (px)", min_value=20, max_value=160, value=70, step=10
        )

        sel_comp = comp_by_uid[chosen_uid]
        zoom_views = extract_component_zoom_views(
            cad_rgb=cad_rgb,
            physical_rgb=physical_rgb,
            cad_vis=cad_vis,
            real_vis=real_vis,
            comp_result=sel_comp,
            mask_bundle=mask_bundle,
            padding_px=zoom_pad,
        )
        badge_cls = (
            "vi-present"
            if sel_comp.status == "PRESENT"
            else ("vi-absent" if sel_comp.status == "ABSENT" else "vi-review")
        )
        st.markdown(
            f"""
            <div class="vi-section-card">
              <span class="vi-badge {badge_cls}">{sel_comp.status}</span>
              &nbsp; <strong style="font-size:1.05rem;">#{sel_comp.stencil_value} {sel_comp.name}</strong>
              &nbsp; <code style="color:#94A3B8;">{sel_comp.unique_id}</code>
              &nbsp;|&nbsp; Category: <code>{sel_comp.category}</code>
              &nbsp;|&nbsp; Heuristic Score: <code>{sel_comp.detection_score:.4f}</code>
              &nbsp;|&nbsp; Area: <code>{sel_comp.pixel_area:,} px</code>
              &nbsp;|&nbsp; Shift: <code>{sel_comp.displacement_px} px ({sel_comp.displacement_norm:.1f} px)</code><br/>
              <span style="color:#CBD5E1; font-size:0.88rem; display:inline-block; margin-top:6px;">
                {sel_comp.explanation}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if zoom_views:
            z1, z2, z3, z4, z5 = st.columns(5)
            z1.image(zoom_views["cad_raw"], caption="CAD Raw Crop", width="stretch")
            z2.image(zoom_views["phys_raw"], caption="Physical Raw Crop", width="stretch")
            z3.image(zoom_views["cad_ann"], caption="CAD Annotated", width="stretch")
            z4.image(zoom_views["phys_ann"], caption="Physical Annotated", width="stretch")
            z5.image(zoom_views["mask_crop"], caption="Stencil Mask", width="stretch")

        with st.expander("Component Evidence Cue Breakdown", expanded=(sel_comp.status != "PRESENT")):
            cue_keys = [
                ("edge_correspondence", "Edge Correspondence"),
                ("texture_appearance", "Texture & Specular"),
                ("grad_orient_sim", "Gradient Orient"),
                ("contour_shape_sim", "Contour Hu Shape"),
                ("template_match_ncc", "Template NCC"),
                ("ssim", "CAD SSIM"),
                ("local_feature_sim", "ORB Features"),
                ("hole_penalty", "Hole/Dark Penalty"),
                ("verified_ref_sim", "Verified Ref Sim"),
            ]
            cue_rows = [
                {"Evidence Cue": label, "Value": sel_comp.metrics[k]}
                for k, label in cue_keys
                if k in sel_comp.metrics
            ]
            if cue_rows:
                st.dataframe(
                    pd.DataFrame(cue_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Value": st.column_config.ProgressColumn(
                            "Score / Value", min_value=0.0, max_value=1.0, format="%.4f"
                        )
                    },
                )
    else:
        st.info("No visible components available for zoom inspection.")

    st.markdown("---")
    st.markdown("#### ⬇ Export Inspection Outputs & Reports")
    df_export = inspection_to_dataframe(result)
    json_export = json.dumps(inspection_to_dict(result), indent=2)
    md_export = _build_markdown_summary(result, elapsed_sec)

    ex1, ex2, ex3, ex4, ex5, ex6 = st.columns(6)
    ex1.download_button(
        "⬇ Combined PNG",
        data=_image_to_png_bytes(board_vis),
        file_name=f"{result.case_id}_{result.sample_name}_screenshot.png",
        mime="image/png",
        width="stretch",
    )
    ex2.download_button(
        "⬇ Physical PNG",
        data=_image_to_png_bytes(real_vis),
        file_name=f"{result.case_id}_{result.sample_name}_real_annotated.png",
        mime="image/png",
        width="stretch",
    )
    ex3.download_button(
        "⬇ CAD PNG",
        data=_image_to_png_bytes(cad_vis),
        file_name=f"{result.case_id}_{result.sample_name}_cad_annotated.png",
        mime="image/png",
        width="stretch",
    )
    ex4.download_button(
        "⬇ CSV Table",
        data=df_export.to_csv(index=False).encode("utf-8"),
        file_name=f"{result.case_id}_{result.sample_name}_components.csv",
        mime="text/csv",
        width="stretch",
    )
    ex5.download_button(
        "⬇ JSON Report",
        data=json_export.encode("utf-8"),
        file_name=f"{result.case_id}_{result.sample_name}_report.json",
        mime="application/json",
        width="stretch",
    )
    ex6.download_button(
        "⬇ Markdown Summary",
        data=md_export.encode("utf-8"),
        file_name=f"{result.case_id}_{result.sample_name}_summary.md",
        mime="text/markdown",
        width="stretch",
    )

with tab_table:
    f1, f2, f3, f4 = st.columns([1.8, 1.2, 1.2, 1.0])
    status_filter = f1.multiselect(
        "Filter by Detection Status",
        options=["PRESENT", "ABSENT", "REVIEW_REQUIRED", "NOT_VISIBLE"],
        default=["PRESENT", "ABSENT", "REVIEW_REQUIRED"],
    )
    cat_filter = f2.multiselect(
        "Filter by Category",
        options=["structural", "washer", "fastener"],
        default=["structural", "washer", "fastener"],
    )
    search_q = f3.text_input("Search Part Name / ID", value="")
    sort_by = f4.selectbox(
        "Sort Order",
        options=["Status Severity", "Score (Low → High)", "Score (High → Low)", "Stencil ID"],
    )

    df_raw = inspection_to_dataframe(result)
    severity_rank = {"ABSENT": 0, "REVIEW_REQUIRED": 1, "PRESENT": 2, "NOT_VISIBLE": 3}
    df_raw["_sev"] = df_raw["status"].map(severity_rank)

    df_filtered = df_raw[
        df_raw["status"].isin(status_filter) & df_raw["category"].isin(cat_filter)
    ].copy()
    if search_q.strip():
        q = search_q.strip().lower()
        df_filtered = df_filtered[
            df_filtered["part_name"].str.lower().str.contains(q)
            | df_filtered["unique_id"].str.lower().str.contains(q)
        ]

    if sort_by == "Status Severity":
        df_filtered = df_filtered.sort_values(["_sev", "stencil_value"])
    elif sort_by == "Score (Low → High)":
        df_filtered = df_filtered.sort_values(["detection_score", "stencil_value"])
    elif sort_by == "Score (High → Low)":
        df_filtered = df_filtered.sort_values(["detection_score", "stencil_value"], ascending=[False, True])
    else:
        df_filtered = df_filtered.sort_values("stencil_value")

    df_view = df_filtered[
        [
            "unique_id",
            "stencil_value",
            "part_name",
            "category",
            "status",
            "detection_score",
            "pixel_area",
            "displacement_norm",
            "explanation",
        ]
    ].rename(
        columns={
            "unique_id": "Component ID",
            "stencil_value": "Stencil ID",
            "part_name": "Component Name",
            "category": "Category",
            "status": "Detection Status",
            "detection_score": "Similarity Score",
            "pixel_area": "Area (px)",
            "displacement_norm": "Shift (px)",
            "explanation": "Detection Explanation",
        }
    )

    st.caption(
        f"Showing **{len(df_view)}** of **{len(df_raw)}** components. "
        "Note: Similarity Score is a heuristic multi-cue score in [0, 1], not a calibrated probability."
    )
    st.dataframe(
        df_view,
        width="stretch",
        hide_index=True,
        column_config={
            "Similarity Score": st.column_config.ProgressColumn(
                "Similarity Score", min_value=0.0, max_value=1.0, format="%.4f"
            ),
            "Area (px)": st.column_config.NumberColumn("Area (px)", format="%d"),
            "Shift (px)": st.column_config.NumberColumn("Shift (px)", format="%.1f"),
        },
    )

with tab_analytics:
    ch1, ch2 = st.columns([1, 1.35])
    fig_dist, fig_scores = _render_analytics_charts(
        result, cfg.present_score_threshold, cfg.absent_score_threshold
    )
    ch1.pyplot(fig_dist)
    ch2.pyplot(fig_scores)
    plt.close(fig_dist)
    plt.close(fig_scores)

    st.markdown("#### Missing & Review-Required Component Summary")
    flagged = [c for c in result.components if c.status in ("ABSENT", "REVIEW_REQUIRED")]
    if not flagged:
        st.success("All visible components verified PRESENT with zero missing or review-required parts.")
    else:
        for c in flagged:
            badge_cls = "vi-absent" if c.status == "ABSENT" else "vi-review"
            exp_txt = c.expected_location.get("bbox") if c.expected_location else "N/A"
            det_txt = (
                f"{c.detected_location.get('bbox')} (shift={c.displacement_px} px)"
                if c.detected_location
                else "Not detected at expected location"
            )
            st.markdown(
                f"""
                <div class="vi-alert-card">
                  <span class="vi-badge {badge_cls}">{c.status}</span>
                  &nbsp; <strong>#{c.stencil_value} {c.name}</strong> (<code>{c.unique_id}</code>)
                  — Score: <code>{c.detection_score:.4f}</code><br/>
                  <span style="color:#94A3B8; font-size:0.86rem;">
                    Expected BBox: <code>{exp_txt}</code> &nbsp;|&nbsp; Detected: <code>{det_txt}</code><br/>
                    {c.explanation}
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_masks:
    ch = mask_bundle.channel_info
    st.info(
        f"Stencil Plane: **{ch.channel_name}** (RGB index `{ch.channel_index}`, `{ch.encoding}`). "
        "Zero-pixel parts and 1-px anti-aliasing boundary artifacts (`interior_3x3 == 0`) are cleanly isolated as `NOT_VISIBLE`."
    )
    crops = extract_cad_component_crops(cad_rgb, mask_bundle)
    ext_map = render_cad_extraction_map(cad_rgb, mask_bundle, case_id=result.case_id)
    ext_grid = render_extracted_components_grid(crops, mask_bundle, case_id=result.case_id)
    m1, m2 = st.columns(2)
    m1.image(ext_map, caption="CAD Component Boundaries & Unique Stencil IDs", width="stretch")
    m2.image(ext_grid, caption="Extracted CAD Component Cutouts", width="stretch")
    st.dataframe(
        extracted_components_to_dataframe(mask_bundle, case_id=result.case_id),
        width="stretch",
        hide_index=True,
    )

with tab_reg:
    if reg.needs_manual_review:
        st.warning(f"Manual review flagged: {reg.note}")
    else:
        st.success(reg.note)
    reg_vis = render_registration_visualizations(prep, reg, result.case_id, result.sample_name)
    st.image(reg_vis["preprocessing_stages"], caption="7-Stage Preprocessing Pipeline (Gray → Lighting → CLAHE → Denoised → Scharr → Canny)", width="stretch")
    rc1, rc2 = st.columns(2)
    rc1.image(reg_vis["cad_real_overlay"], caption="CAD & Aligned Physical Overlay (Cyan = Structural ROI)", width="stretch")
    rc2.image(reg_vis["edge_comparison"], caption="Structural Edge Comparison (Before vs. After Registration)", width="stretch")
    cand_df = pd.DataFrame(
        [
            {
                "Method": c.method,
                "Plausible": c.plausible,
                "Status / Rejection": c.rejection_reason,
                "Scale (sx, sy)": f"({c.scale_x:.3f}, {c.scale_y:.3f})",
                "Rot (deg)": c.rotation_deg,
                "Corner Shift (px)": c.corner_shift_px,
                "Grad NCC": c.grad_ncc,
                "Edge F1": c.edge_f1,
                "Chamfer (px)": c.chamfer_dist_px,
                "Inliers/Matches": f"{c.inliers}/{c.total_matches}",
            }
            for c in reg.candidates
        ]
    )
    st.dataframe(cand_df, width="stretch", hide_index=True)

with tab_arch:
    st.markdown("### 🏗️ Problem Statement 2 — High-Level 3D CAD Metrology Architecture")
    st.markdown(
        "> **Scope Boundary:** **Problem Statement 1 (2D Presence Verification)** is implemented and running live in this application. "
        "**Problem Statement 2** defines the proposed calibrated 10-stage architecture to verify component **3D location ($X, Y, Z$)**, "
        "**orientation & tilt**, **physical dimensions ($L, W, H, D, A_{\\text{mm}^2}$)**, and **geometric tolerances** in millimetres against a 3D CAD model."
    )

    svg_bytes = _load_static_doc_bytes("docs/architecture_diagram.svg")
    if svg_bytes is not None:
        st.image(svg_bytes.decode("utf-8"), caption="VisionInspect AI — End-to-End Architecture Diagram (PS1 Implemented vs. PS2 Proposed)", width="stretch")

    st.markdown("#### Pixel Measurements vs. Physical Millimetre Scale")
    st.warning(
        "**Fundamental Monocular Limitation:** From a single uncalibrated monocular RGB photograph, absolute 3D dimensions and out-of-plane "
        "$Z$ coordinates cannot be recovered reliably because perspective projection $\\lambda \\tilde{\\mathbf{u}} = K[R \\mid \\mathbf{t}]\\mathbf{X}$ "
        "is scale-invariant. Reliable millimetre metrology requires **Zhang camera calibration ($K, \\mathbf{d}$)** plus either: "
        "**(1)** CAD planar datum ray-intersection, **(2)** certified fiducial reference scale, **(3)** RGB-D active depth, or **(4)** calibrated stereo/multi-view triangulation."
    )

    arch_col1, arch_col2 = st.columns(2)
    with arch_col1:
        st.markdown(
            """
            #### 10-Stage Metrology Pipeline
            1. **Camera Calibration & Undistortion:** Zhang checkerboard intrinsics $K$ & Brown-Conrady distortion correction (`cv2.undistort`), followed by PS1 Retinex/CLAHE/Scharr preprocessing.
            2. **Camera Pose Estimation:** 6-DoF $T_{\\text{cam}\\leftarrow\\text{CAD}} \\in SE(3)$ via structural `cv2.solvePnPRansac` or FoundationPose.
            3. **CAD-to-Real Registration:** PS1 structural-ROI ECC/edge affine extended to $SE(3)$ Edge-ICP projection ($P = K[R\\mid\\mathbf{t}]$).
            4. **AI Instance Segmentation:** Mask R-CNN / Mask2Former / SAM 2 on real frames to extract true physical contours independent of expected CAD masks.
            5. **Component Identification & Association:** Hungarian bipartite assignment (`scipy.optimize.linear_sum_assignment`) handling repeated identical parts (`M8_nuts`, `large_washer`).
            """
        )
    with arch_col2:
        st.markdown(
            """
            #### Metrology Verification & Decision Engine
            6. **2D Sub-Pixel & 3D Metric Centroids:** Image moments $(m_{10}/m_{00}, m_{01}/m_{00})$ intersected with CAD plane / RGB-D point clouds.
            7. **Position & Orientation Verification:** Centroid error $e_{\\text{pos}}$ [mm], PCA/RANSAC normal tilt $\\Delta\\theta_{\\text{tilt}}$, $k$-fold symmetry spin $\\Delta\\phi_{\\text{sym}}$ ($60^\\circ$ for hex fasteners), and neighbour-graph pitch spacing.
            8. **Dimension & Geometry Verification:** Metric OBB $(L, W, H)$, ellipse-compensated diameter $D$, Jacobian area $A_{\\text{mm}^2}$, and symmetric Chamfer / $d_{H95}$ shape error.
            9. **Engineering Tolerance Evaluation:** Class-specific GD&T thresholds $\\tau_m$ with propagated uncertainty guardband $\\pm k_g \\sigma_m$.
            10. **Quality Decision Engine:** Deterministic **`PASS`**, **`FAIL`**, or **`REVIEW`** verdict.
            """
        )

    pdf_bytes = _load_static_doc_bytes("docs/ARCHITECTURE.pdf")
    md_arch_bytes = _load_static_doc_bytes("docs/ARCHITECTURE.md")
    dl_a1, dl_a2 = st.columns(2)
    if pdf_bytes is not None:
        dl_a1.download_button(
            "⬇ Download Full PS2 Architecture PDF",
            data=pdf_bytes,
            file_name="VisionInspect_AI_Architecture_PS2.pdf",
            mime="application/pdf",
            width="stretch",
        )
    if md_arch_bytes is not None:
        dl_a2.download_button(
            "⬇ Download Architecture Specification (MD)",
            data=md_arch_bytes,
            file_name="ARCHITECTURE.md",
            mime="text/markdown",
            width="stretch",
        )

with tab_about:
    st.markdown("### ℹ️ About VisionInspect AI — Methodology, Benchmark & Limitations")
    ab1, ab2 = st.columns(2)
    with ab1:
        st.markdown(
            """
            #### Core Inspection Methodology (PS1)
            - **Stencil Mask Parsing (`src/mask_parser.py`):** Extracts exact discrete `StencilValue` IDs from the Red channel (`R`), applying a $3\\times 3$ interior erosion filter to isolate occluded or 1-px anti-aliasing artifacts safely as `NOT_VISIBLE`.
            - **Domain-Resilient Preprocessing (`src/preprocessing.py`):** Strips partial alpha halos cleanly, applies Lab-L Retinex illumination normalization (`65%` normalized + `35%` raw), CLAHE, Gaussian denoising, Scharr derivatives, adaptive Canny edges, and HOG descriptors.
            - **Structural-ROI Registration (`src/registration.py`):** Evaluates `pre_aligned`, `sift_ransac`, `orb_ransac`, Gradient-ECC, and distance-transform `edge_based` alignment anchored strictly on stable assembly plates/boxes behind QR affine plausibility checks (`scale`, `rotation`, `shear`, `corner_shift`).
            - **Hybrid Multi-Cue Detector (`src/part_detector.py`):** Combines 7 structural/texture/gradient/shape cues, bounded local template search, circular empty-hole / dark-occlusion rejection, and a Verified Physical Reference baseline.
            """
        )
    with ab2:
        st.markdown(
            """
            #### Technology Stack & Workflow
            - **Backend CV & Numerics:** Python 3.11, OpenCV, NumPy, scikit-image, Pillow, Pandas, Matplotlib, pytest (27 automated tests). Optional DINOv2 cue via PyTorch (`--use-dinov2`).
            - **Verification Workflow:**
              1. Select a dataset test case or upload custom CAD/Mask/JSON/Physical files.
              2. Tune `Present` / `Absent` thresholds or toggle `Use Verified Physical Reference`.
              3. Inspect full-frame Grid / Wipe Slider + Hi-Res Zoom Loupe on missing (`Red`) or displaced (`Amber`) parts.
              4. Export annotated PNGs, CSV/JSON/Markdown inspection reports.

            #### Benchmark Results (`EVALUATION_REPORT.md`)
            - **Dataset Scope:** `5` physical images (`160` listed component-image instances).
            - **Reliable Visible Accuracy (`58` instances):** **1.0000** (`1.00` missing recall/precision/F1 across all `5` genuinely absent fasteners/washers).
            - **Non-Visible Safety:** **`0 / 96`** occluded/`NOT_VISIBLE` components leaked into `ABSENT`.
            """
        )

    st.markdown("#### Honest Limitations")
    st.info(
        "1. **Small Dataset Scale:** Only 5 images (5 missing components) of one assembly geometry are included; production generalization requires larger multi-view benchmarks.\n"
        "2. **Silhouette Boundary Edge (`sv=27`):** `hex nut ...1.003` on the outer silhouette edge of `TestCase1/BG_00_TestImage3.png` (`UNCERTAIN` GT) scores `0.6628` (`PRESENT`) due to background cloth texture under a ~1 px shift.\n"
        "3. **Severe Noise & Lighting:** Synthetic Gaussian noise $\\sigma=24$ reduces strict accuracy to `38.2%`.\n"
        "4. **2D Monocular Scope:** Real-world millimetre position and dimensions require calibrated 3D sensors/CAD projection as specified in the **System Architecture (PS2)** tab."
    )
