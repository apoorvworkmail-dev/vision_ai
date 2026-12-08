"""Side-by-side Real vs. CAD visualization with color-coded highlights and legend."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import InspectionConfig
from src.mask_parser import ExtractedComponentCrop, ParsedMaskBundle
from src.part_detector import ComponentDetectionResult, InspectionResult
from src.preprocessing import PreprocessedPair
from src.registration import RegistrationResult, warp_binary_mask, warp_physical_to_cad


def _status_color(status: str, cfg: InspectionConfig) -> tuple[int, int, int]:
    if status == "PRESENT":
        return cfg.color_present_rgb
    if status == "ABSENT":
        return cfg.color_absent_rgb
    if status == "REVIEW_REQUIRED":
        return cfg.color_uncertain_rgb
    return cfg.color_non_visible_rgb


def _draw_dashed_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 4,
    dash_len: int = 24,
) -> None:
    """Draw a dashed rectangle for missing/uncertain expected locations."""
    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for (sx, sy), (ex, ey) in edges:
        length = float(np.hypot(ex - sx, ey - sy))
        if length < 1:
            continue
        steps = max(1, int(length // (2 * dash_len)))
        for i in range(steps + 1):
            t0 = min(1.0, (i * 2 * dash_len) / length)
            t1 = min(1.0, ((i * 2 + 1) * dash_len) / length)
            p0 = (int(round(sx + (ex - sx) * t0)), int(round(sy + (ey - sy) * t0)))
            p1 = (int(round(sx + (ex - sx) * t1)), int(round(sy + (ey - sy) * t1)))
            cv2.line(img, p0, p1, color, thickness, lineType=cv2.LINE_AA)


def _draw_label_badge(
    img: np.ndarray,
    text: str,
    anchor_xy: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
) -> None:
    """Draw a high-contrast pill label anchored near a component."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = max(6, int(round(8 * font_scale)))
    ax = int(np.clip(anchor_xy[0] - tw // 2, 4, max(4, w - tw - 2 * pad - 4)))
    ay = int(np.clip(anchor_xy[1], th + 2 * pad + 4, h - 6))

    cv2.rectangle(
        img,
        (ax, ay - th - 2 * pad),
        (ax + tw + 2 * pad, ay),
        (18, 22, 28),
        -1,
    )
    cv2.rectangle(
        img,
        (ax, ay - th - 2 * pad),
        (ax + tw + 2 * pad, ay),
        color,
        max(2, thickness),
    )
    cv2.putText(
        img,
        text,
        (ax + pad, ay - pad - baseline // 2 + 2),
        font,
        font_scale,
        (248, 250, 252),
        thickness,
        lineType=cv2.LINE_AA,
    )


def render_inspection_overlay(
    cad_rgb: np.ndarray,
    physical_rgb: np.ndarray,
    mask_bundle: ParsedMaskBundle,
    inspection: InspectionResult,
    config: InspectionConfig | None = None,
    max_panel_width: int = 1280,
    show_segmentation: bool = True,
    show_bboxes: bool = True,
    show_labels: bool = True,
    highlight_unique_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render annotated Real image, annotated CAD image, and side-by-side comparison.

    Returns ``(annotated_real_rgb, annotated_cad_rgb, combined_comparison_rgb)``.
    """
    cfg = config or InspectionConfig()
    h, w = cad_rgb.shape[:2]
    scale_factor = max(0.7, w / 2000.0)
    contour_th = max(2, int(round(3.0 * scale_factor)))
    font_scale = 0.65 * scale_factor
    font_th = max(1, int(round(1.6 * scale_factor)))

    real_vis = physical_rgb.copy()
    cad_vis = cad_rgb.copy()

    mask_by_sv = {c.spec.stencil_value: c for c in mask_bundle.visible_components}

    # Draw largest structural parts first so fasteners remain clearly visible on top
    ordered_results = sorted(
        [r for r in inspection.components if r.is_visible],
        key=lambda r: r.pixel_area,
        reverse=True,
    )

    for res in ordered_results:
        parsed = mask_by_sv.get(res.stencil_value)
        if parsed is None or parsed.mask is None:
            continue

        cad_mask = parsed.mask
        real_mask = (
            warp_binary_mask(cad_mask, inspection.registration.warp_matrix)
            if inspection.registration.applied
            else cad_mask
        )

        color = _status_color(res.status, cfg)
        fill_alpha = cfg.overlay_alpha if res.category != "structural" else cfg.overlay_alpha * 0.35

        # Semi-transparent fill + contours + bounding boxes on CAD & Real
        for canvas, m in ((cad_vis, cad_mask), (real_vis, real_mask)):
            if not np.any(m):
                continue
            if show_segmentation:
                overlay = canvas[m].astype(np.float32)
                blended = (1.0 - fill_alpha) * overlay + fill_alpha * np.array(color, dtype=np.float32)
                canvas[m] = np.clip(blended, 0, 255).astype(np.uint8)

                contours, _ = cv2.findContours(
                    m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, contours, -1, color, contour_th, lineType=cv2.LINE_AA)

            if show_bboxes and (res.status in ("ABSENT", "REVIEW_REQUIRED") or res.category != "structural"):
                ys, xs = np.where(m)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                pad = max(6, int(round(8 * scale_factor)))
                bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
                bx2, by2 = min(w - 1, x2 + pad), min(h - 1, y2 + pad)
                if res.status in ("ABSENT", "REVIEW_REQUIRED"):
                    _draw_dashed_rect(
                        canvas,
                        bx1,
                        by1,
                        bx2,
                        by2,
                        color,
                        thickness=contour_th,
                        dash_len=max(12, int(round(16 * scale_factor))),
                    )
                elif not show_segmentation:
                    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, max(2, contour_th - 1))

            # If a displaced component was detected nearby in the Real image, outline its detected location too
            if show_bboxes and canvas is real_vis and res.status == "REVIEW_REQUIRED" and res.detected_location and res.displacement_norm > 5.0:
                db = res.detected_location.get("bbox")
                if db:
                    cv2.rectangle(real_vis, (int(db[0]), int(db[1])), (int(db[2]), int(db[3])), (255, 220, 40), contour_th)

    # Draw text labels in a second pass so contours never overlap badges
    if show_labels:
        for res in ordered_results:
            if res.category == "structural" and res.status == "PRESENT":
                continue  # Keep large box/cover clean; show status in header/table
            parsed = mask_by_sv.get(res.stencil_value)
            if parsed is None or parsed.centroid is None or res.centroid is None:
                continue

            color = _status_color(res.status, cfg)
            tag = f"#{res.stencil_value} {res.name}"
            if res.status == "ABSENT":
                tag = f"[ABSENT] {tag}"
            elif res.status == "REVIEW_REQUIRED":
                tag = f"[REVIEW] {tag}"

            _draw_label_badge(
                cad_vis,
                tag,
                (int(parsed.centroid[0]), int(parsed.bbox[1]) - 8 if parsed.bbox else int(parsed.centroid[1])),
                color,
                font_scale=font_scale * 0.85,
                thickness=font_th,
            )
            _draw_label_badge(
                real_vis,
                tag,
                (int(res.centroid[0]), int(res.bbox[1]) - 8 if res.bbox else int(res.centroid[1])),
                color,
                font_scale=font_scale * 0.85,
                thickness=font_th,
            )

    # Highlight currently inspected component with a precision reticle (visual focus only)
    if highlight_unique_id:
        sel = next((r for r in ordered_results if r.unique_id == highlight_unique_id), None)
        if sel is not None:
            parsed_sel = mask_by_sv.get(sel.stencil_value)
            ret_col = (56, 189, 248)  # Precision sky cyan
            ret_pad = max(14, int(round(18 * scale_factor)))
            ret_th = max(3, contour_th + 1)
            for canvas, b in (
                (cad_vis, parsed_sel.bbox if parsed_sel else None),
                (real_vis, sel.bbox),
            ):
                if b is None:
                    continue
                x1 = max(2, int(b[0]) - ret_pad)
                y1 = max(2, int(b[1]) - ret_pad)
                x2 = min(w - 3, int(b[2]) + ret_pad)
                y2 = min(h - 3, int(b[3]) + ret_pad)
                arm = max(16, min(40, (x2 - x1) // 3, (y2 - y1) // 3))
                for (px, py, dx_s, dy_s) in (
                    (x1, y1, 1, 1),
                    (x2, y1, -1, 1),
                    (x1, y2, 1, -1),
                    (x2, y2, -1, -1),
                ):
                    cv2.line(canvas, (px, py), (px + dx_s * arm, py), ret_col, ret_th, lineType=cv2.LINE_AA)
                    cv2.line(canvas, (px, py), (px, py + dy_s * arm), ret_col, ret_th, lineType=cv2.LINE_AA)

    # Resize panels proportionally for crisp side-by-side output
    panel_scale = min(1.0, max_panel_width / float(w))
    pw = int(round(w * panel_scale))
    ph = int(round(h * panel_scale))
    real_small = cv2.resize(real_vis, (pw, ph), interpolation=cv2.INTER_AREA)
    cad_small = cv2.resize(cad_vis, (pw, ph), interpolation=cv2.INTER_AREA)

    # Compose top title bar + side-by-side panels + bottom legend/non-visible footer
    header_h = 68
    footer_h = 115
    gap = 12
    total_w = pw * 2 + gap
    total_h = header_h + ph + footer_h
    board = np.full((total_h, total_w, 3), (15, 23, 42), dtype=np.uint8)

    board[header_h : header_h + ph, 0:pw] = real_small
    board[header_h : header_h + ph, pw + gap : pw * 2 + gap] = cad_small

    counts = inspection.summary_counts
    title = (
        f"{inspection.case_id} | {inspection.sample_name} | "
        f"PRESENT: {counts['PRESENT']}  ABSENT: {counts['ABSENT']}  "
        f"REVIEW: {counts['REVIEW_REQUIRED']}  NOT_VISIBLE: {counts['NOT_VISIBLE']}"
    )
    cv2.putText(board, title, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(board, "PHYSICAL (REAL)", (pw - 205, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (148, 163, 184), 2, cv2.LINE_AA)
    cv2.putText(board, "CAD REFERENCE", (pw + gap + 16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (148, 163, 184), 2, cv2.LINE_AA)

    # Legend items in footer
    fy = header_h + ph + 36
    legend_items = [
        ("PRESENT", cfg.color_present_rgb),
        ("ABSENT (Expected Location)", cfg.color_absent_rgb),
        ("REVIEW_REQUIRED", cfg.color_uncertain_rgb),
        ("NOT_VISIBLE (Occluded in CAD)", cfg.color_non_visible_rgb),
    ]
    lx = 24
    for label, col in legend_items:
        cv2.rectangle(board, (lx, fy - 18), (lx + 24, fy + 4), col, -1)
        cv2.putText(board, label, (lx + 34, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (226, 232, 240), 1, cv2.LINE_AA)
        lx += 340

    non_vis_names = [c.name for c in inspection.components if not c.is_visible]
    nv_preview = ", ".join(non_vis_names[:10])
    if len(non_vis_names) > 10:
        nv_preview += f", ... (+{len(non_vis_names) - 10} more)"
    cv2.putText(
        board,
        f"Non-visible / occluded IDs ({len(non_vis_names)}): {nv_preview}",
        (24, fy + 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    return real_vis, cad_vis, board


def _distinct_palette_rgb(n: int) -> list[tuple[int, int, int]]:
    """Generate ``n`` distinct saturated RGB colors via HSV spacing."""
    colors: list[tuple[int, int, int]] = []
    for i in range(max(1, n)):
        hue = int((i * 180 / max(1, n)) % 180)
        hsv = np.uint8([[[hue, 210, 235]]])
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
        colors.append((int(rgb[0]), int(rgb[1]), int(rgb[2])))
    return colors


def render_cad_extraction_map(
    cad_rgb: np.ndarray,
    mask_bundle: ParsedMaskBundle,
    case_id: str,
    max_width: int = 1600,
) -> np.ndarray:
    """Render CAD image annotated with every visible component's contour, bbox, and name."""
    h, w = cad_rgb.shape[:2]
    scale_factor = max(0.7, w / 2000.0)
    contour_th = max(2, int(round(3.0 * scale_factor)))
    font_scale = 0.60 * scale_factor
    font_th = max(1, int(round(1.5 * scale_factor)))

    canvas = cad_rgb.copy()
    visible_sorted = sorted(
        mask_bundle.visible_components,
        key=lambda c: c.cleaned_pixel_count,
        reverse=True,
    )
    palette = _distinct_palette_rgb(len(visible_sorted))
    color_by_uid = {c.unique_id: palette[idx] for idx, c in enumerate(visible_sorted)}

    # Pass 1: tinted masks, exact OpenCV contours, and bounding boxes
    for comp in visible_sorted:
        col = color_by_uid[comp.unique_id]
        m = comp.mask
        alpha = 0.22 if comp.cleaned_pixel_count > 0.1 * h * w else 0.36
        blended = (1.0 - alpha) * canvas[m].astype(np.float32) + alpha * np.array(col, dtype=np.float32)
        canvas[m] = np.clip(blended, 0, 255).astype(np.uint8)

        for cnt in comp.contours:
            cv2.drawContours(canvas, [cnt.reshape(-1, 1, 2)], -1, col, contour_th, lineType=cv2.LINE_AA)

        if comp.bbox is not None and comp.cleaned_pixel_count <= 0.25 * h * w:
            x1, y1, x2, y2 = comp.bbox
            cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), col, max(1, contour_th - 1))

    # Pass 2: centroids and component name badges
    for comp in visible_sorted:
        col = color_by_uid[comp.unique_id]
        if comp.centroid is None or comp.bbox is None:
            continue
        cx, cy = int(round(comp.centroid[0])), int(round(comp.centroid[1]))
        cv2.circle(canvas, (cx, cy), max(4, int(round(5 * scale_factor))), (255, 255, 255), -1)
        label = f"#{comp.spec.stencil_value} {comp.display_name}"
        anchor_y = comp.bbox[1] - 8 if comp.cleaned_pixel_count <= 0.25 * h * w else comp.bbox[1] + 45
        _draw_label_badge(canvas, label, (cx, anchor_y), col, font_scale=font_scale, thickness=font_th)

    # Resize to manageable width and add summary header
    out_scale = min(1.0, max_width / float(w))
    ow, oh = int(round(w * out_scale)), int(round(h * out_scale))
    resized = cv2.resize(canvas, (ow, oh), interpolation=cv2.INTER_AREA)

    header_h = 64
    board = np.full((oh + header_h, ow, 3), (15, 23, 42), dtype=np.uint8)
    board[header_h:, :] = resized
    ch = mask_bundle.channel_info
    header = (
        f"{case_id} CAD Component Extraction | Total Listed: {len(mask_bundle.components)} | "
        f"VISIBLE: {len(mask_bundle.visible_components)} | NOT_VISIBLE: {len(mask_bundle.non_visible_components)} | "
        f"Channel: {ch.channel_name}"
    )
    cv2.putText(board, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (248, 250, 252), 2, cv2.LINE_AA)
    return board


def render_extracted_components_grid(
    crops: dict[str, ExtractedComponentCrop],
    mask_bundle: ParsedMaskBundle,
    case_id: str,
    cols: int = 4,
    tile_w: int = 340,
    tile_h: int = 280,
) -> np.ndarray:
    """Render a labeled contact sheet of all extracted individual CAD component crops."""
    visible_comps = mask_bundle.visible_components
    if not visible_comps:
        board = np.full((120, 800, 3), (15, 23, 42), dtype=np.uint8)
        cv2.putText(board, f"{case_id}: No visible components extracted", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (248, 250, 252), 2)
        return board

    rows = int(np.ceil(len(visible_comps) / float(cols)))
    header_h = 56
    pad = 12
    board_w = cols * tile_w + (cols + 1) * pad
    board_h = header_h + rows * tile_h + (rows + 1) * pad
    board = np.full((board_h, board_w, 3), (15, 23, 42), dtype=np.uint8)

    cv2.putText(
        board,
        f"{case_id} — Extracted Individual CAD Components ({len(visible_comps)} VISIBLE)",
        (16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )

    for idx, comp in enumerate(visible_comps):
        crop = crops.get(comp.unique_id)
        if crop is None:
            continue
        r = idx // cols
        c = idx % cols
        tx = pad + c * (tile_w + pad)
        ty = header_h + pad + r * (tile_h + pad)

        # Tile background card
        cv2.rectangle(board, (tx, ty), (tx + tile_w, ty + tile_h), (30, 41, 59), -1)
        cv2.rectangle(board, (tx, ty), (tx + tile_w, ty + tile_h), (71, 85, 105), 1)

        # Fit RGBA crop inside tile image area with dark checkerboard/slate backdrop
        img_box_h = tile_h - 62
        img_box_w = tile_w - 20
        ch_px, cw_px = crop.rgba_crop.shape[:2]
        fit_scale = min(img_box_w / max(1, cw_px), img_box_h / max(1, ch_px))
        nw = max(1, int(round(cw_px * fit_scale)))
        nh = max(1, int(round(ch_px * fit_scale)))

        rgb_res = cv2.resize(crop.rgba_crop[:, :, :3], (nw, nh), interpolation=cv2.INTER_AREA)
        alpha_res = cv2.resize(crop.rgba_crop[:, :, 3], (nw, nh), interpolation=cv2.INTER_NEAREST) > 127

        ox = tx + 10 + (img_box_w - nw) // 2
        oy = ty + 10 + (img_box_h - nh) // 2
        roi = board[oy : oy + nh, ox : ox + nw]
        roi[alpha_res] = rgb_res[alpha_res]

        title = f"#{comp.spec.stencil_value} {comp.display_name}"
        if len(title) > 34:
            title = title[:31] + "..."
        meta = f"{comp.width_px}x{comp.height_px} px | area={comp.cleaned_pixel_count:,}"
        cv2.putText(board, title, (tx + 10, ty + tile_h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)
        cv2.putText(board, meta, (tx + 10, ty + tile_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)

    return board


def render_preprocessing_strip(
    prep: PreprocessedPair,
    case_id: str,
    sample_name: str,
    panel_width: int = 520,
) -> np.ndarray:
    """Render a 2x3 contact sheet illustrating every preprocessing stage on the physical photo."""
    h, w = prep.physical_gray.shape
    pw = panel_width
    ph = max(120, int(round(h * (pw / float(w)))))

    def _to_rgb(gray_or_float: np.ndarray, is_mag: bool = False) -> np.ndarray:
        if is_mag:
            p99 = float(np.percentile(gray_or_float, 99.5))
            scaled = np.clip((gray_or_float / max(1e-6, p99)) * 255.0, 0, 255).astype(np.uint8)
            rgb = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        else:
            u8 = np.clip(gray_or_float, 0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
        return cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)

    panels = [
        ("1. Grayscale", _to_rgb(prep.physical_gray)),
        ("2. Lighting Normalized (Lab-L)", _to_rgb(prep.physical_lit_norm)),
        ("3. CLAHE Enhanced", _to_rgb(prep.physical_clahe)),
        ("4. Denoised", _to_rgb(prep.physical_denoised)),
        ("5. Scharr Gradient Magnitude", _to_rgb(prep.physical_grad_mag, is_mag=True)),
        ("6. Adaptive Canny Edges", _to_rgb(prep.physical_canny)),
    ]

    pad = 12
    header_h = 54
    label_h = 30
    board_w = 3 * pw + 4 * pad
    board_h = header_h + 2 * (ph + label_h) + 3 * pad
    board = np.full((board_h, board_w, 3), (15, 23, 42), dtype=np.uint8)

    cv2.putText(
        board,
        f"{case_id} / {sample_name} — Preprocessing Pipeline Stages (scale={prep.resolution_scale:.2f})",
        (pad, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )

    for idx, (title, img) in enumerate(panels):
        r, c = idx // 3, idx % 3
        x = pad + c * (pw + pad)
        y = header_h + pad + r * (ph + label_h + pad)
        board[y : y + ph, x : x + pw] = img
        cv2.putText(board, title, (x + 6, y + ph + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

    return board


def render_registration_visualizations(
    prep: PreprocessedPair,
    reg: RegistrationResult,
    case_id: str,
    sample_name: str,
    max_panel_width: int = 1280,
) -> dict[str, np.ndarray]:
    """Generate aligned physical, CAD+Real overlay, and edge comparison visualizations."""
    h, w = prep.cad_gray.shape
    aligned_phys = warp_physical_to_cad(prep.physical_rgb, reg)

    # 1. CAD + Real overlay (aligned physical blended with CAD foreground + structural ROI contour)
    overlay = aligned_phys.copy().astype(np.float32)
    fg = prep.cad_fg_mask
    overlay[fg] = 0.55 * aligned_phys[fg].astype(np.float32) + 0.45 * prep.cad_rgb[fg].astype(np.float32)
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    roi_cnts, _ = cv2.findContours(
        prep.structural_roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay_u8, roi_cnts, -1, (0, 255, 255), max(2, int(round(w / 1000.0))), lineType=cv2.LINE_AA)

    # Side-by-side comparison header on overlay
    scale_out = min(1.0, max_panel_width / float(w))
    ow, oh = int(round(w * scale_out)), int(round(h * scale_out))
    overlay_small = cv2.resize(overlay_u8, (ow, oh), interpolation=cv2.INTER_AREA)
    ov_board = np.full((oh + 64, ow, 3), (15, 23, 42), dtype=np.uint8)
    ov_board[64:, :] = overlay_small
    cv2.putText(
        ov_board,
        f"{case_id}/{sample_name} | Method: {reg.selected_method} | Quality: {reg.quality_status}",
        (16, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (248, 250, 252) if not reg.needs_manual_review else (245, 158, 11),
        2,
        cv2.LINE_AA,
    )

    # 2. Edge comparison: Before (Identity) vs After (Selected Transform)
    # Dilate edges slightly for clear 4K->HD visibility
    dil_k = np.ones((max(3, int(round(w / 800.0)) | 1),) * 2, np.uint8)
    cad_e = cv2.dilate(prep.cad_canny, dil_k) > 0
    phys_e_before = cv2.dilate(prep.physical_canny, dil_k) > 0

    if reg.applied:
        aligned_canny = cv2.warpAffine(
            prep.physical_canny,
            reg.phys_to_cad_matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        phys_e_after = cv2.dilate(aligned_canny, dil_k) > 0
    else:
        phys_e_after = phys_e_before

    def _edge_composite(c_mask: np.ndarray, p_mask: np.ndarray) -> np.ndarray:
        vis = np.full((h, w, 3), (12, 16, 24), dtype=np.uint8)
        vis[c_mask & (~p_mask)] = (0, 220, 255)   # CAD only: Cyan
        vis[p_mask & (~c_mask)] = (255, 70, 180)  # Physical only: Magenta
        vis[c_mask & p_mask] = (255, 255, 255)    # Overlap: White
        return cv2.resize(vis, (ow, oh), interpolation=cv2.INTER_AREA)

    edge_before_s = _edge_composite(cad_e, phys_e_before)
    edge_after_s = _edge_composite(cad_e, phys_e_after)

    gap = 12
    eh_total = oh + 108
    ew_total = ow * 2 + gap
    edge_board = np.full((eh_total, ew_total, 3), (15, 23, 42), dtype=np.uint8)
    edge_board[58 : 58 + oh, 0:ow] = edge_before_s
    edge_board[58 : 58 + oh, ow + gap : ow * 2 + gap] = edge_after_s

    cv2.putText(
        edge_board,
        f"BEFORE (Pre-Aligned) | grad_ncc={reg.ecc_before:.3f}",
        (16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (226, 232, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        edge_board,
        f"AFTER ({reg.selected_method}) | grad_ncc={reg.ecc_after:.3f} | shift={reg.corner_shift_px:.1f}px",
        (ow + gap + 16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (34, 197, 94) if not reg.needs_manual_review else (245, 158, 11),
        2,
        cv2.LINE_AA,
    )

    fy = 58 + oh + 32
    for idx, (lbl, col) in enumerate(
        [("CAD Edges Only", (0, 220, 255)), ("Physical Edges Only", (255, 70, 180)), ("Aligned Edge Overlap", (255, 255, 255))]
    ):
        lx = 20 + idx * 310
        cv2.rectangle(edge_board, (lx, fy - 16), (lx + 22, fy + 4), col, -1)
        cv2.putText(edge_board, lbl, (lx + 30, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

    return {
        "aligned_physical": aligned_phys,
        "cad_real_overlay": ov_board,
        "edge_comparison": edge_board,
        "preprocessing_stages": render_preprocessing_strip(prep, case_id, sample_name),
    }


def render_comparison_wipe(
    physical_vis: np.ndarray,
    cad_vis: np.ndarray,
    split_ratio: float = 0.5,
    registration: RegistrationResult | None = None,
    max_width: int = 1600,
) -> np.ndarray:
    """Create a horizontal wipe comparison blending aligned Physical (left) and CAD (right)."""
    h, w = cad_vis.shape[:2]
    phys_aligned = (
        warp_physical_to_cad(physical_vis, registration)
        if registration is not None and registration.applied
        else physical_vis
    )

    scale = min(1.0, max_width / float(w))
    ow, oh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    phys_s = cv2.resize(phys_aligned, (ow, oh), interpolation=cv2.INTER_AREA)
    cad_s = cv2.resize(cad_vis, (ow, oh), interpolation=cv2.INTER_AREA)

    split_x = int(np.clip(round(split_ratio * ow), 0, ow))
    comp = cad_s.copy()
    if split_x > 0:
        comp[:, :split_x] = phys_s[:, :split_x]

    # Precision divider bar and handle grip
    cv2.line(comp, (split_x, 0), (split_x, oh), (56, 189, 248), 3, lineType=cv2.LINE_AA)
    cy = oh // 2
    cv2.circle(comp, (split_x, cy), 18, (15, 23, 42), -1, lineType=cv2.LINE_AA)
    cv2.circle(comp, (split_x, cy), 18, (56, 189, 248), 3, lineType=cv2.LINE_AA)
    cv2.putText(comp, "<|>", (max(4, split_x - 13), cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (248, 250, 252), 1, cv2.LINE_AA)

    if split_x > 160:
        _draw_label_badge(comp, "PHYSICAL (ALIGNED)", (115, 38), (16, 185, 129), 0.52, 1)
    if ow - split_x > 160:
        _draw_label_badge(comp, "CAD REFERENCE", (ow - 105, 38), (59, 130, 246), 0.52, 1)
    return comp


def extract_component_zoom_views(
    cad_rgb: np.ndarray,
    physical_rgb: np.ndarray,
    cad_vis: np.ndarray,
    real_vis: np.ndarray,
    comp_result: ComponentDetectionResult,
    mask_bundle: ParsedMaskBundle,
    padding_px: int = 80,
) -> dict[str, np.ndarray]:
    """Crop high-resolution native CAD, Physical, Annotated, and Stencil Mask views around one part."""
    h, w = cad_rgb.shape[:2]
    parsed = next(
        (c for c in mask_bundle.visible_components if c.spec.stencil_value == comp_result.stencil_value),
        None,
    )
    cad_b = parsed.bbox if (parsed and parsed.bbox) else comp_result.bbox
    phys_b = comp_result.bbox or cad_b
    if cad_b is None or phys_b is None:
        return {}

    def _safe_crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x1 = max(0, int(box[0]) - padding_px)
        y1 = max(0, int(box[1]) - padding_px)
        x2 = min(w, int(box[2]) + padding_px)
        y2 = min(h, int(box[3]) + padding_px)
        return img[y1:y2, x1:x2].copy()

    cx1 = max(0, int(cad_b[0]) - padding_px)
    cy1 = max(0, int(cad_b[1]) - padding_px)
    cx2 = min(w, int(cad_b[2]) + padding_px)
    cy2 = min(h, int(cad_b[3]) + padding_px)

    mask_crop_vis = np.full((cy2 - cy1, cx2 - cx1, 3), (15, 23, 42), dtype=np.uint8)
    if parsed is not None and parsed.mask is not None:
        m_sub = parsed.mask[cy1:cy2, cx1:cx2]
        mask_crop_vis[m_sub] = _status_color(comp_result.status, InspectionConfig())

    return {
        "cad_raw": _safe_crop(cad_rgb, cad_b),
        "phys_raw": _safe_crop(physical_rgb, phys_b),
        "cad_ann": _safe_crop(cad_vis, cad_b),
        "phys_ann": _safe_crop(real_vis, phys_b),
        "mask_crop": mask_crop_vis,
    }

