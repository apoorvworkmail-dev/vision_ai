"""Image preprocessing, resolution normalization, lighting normalization, and edge/gradient extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import hog

from src.config import InspectionConfig
from src.mask_parser import ParsedMaskBundle, classify_component_category, resize_mask_nearest


@dataclass
class PreprocessedPair:
    """Complete set of normalized images, edge maps, gradients, and structural ROIs."""

    cad_rgb: np.ndarray
    physical_rgb: np.ndarray
    cad_gray: np.ndarray
    physical_gray: np.ndarray
    cad_lit_norm: np.ndarray
    physical_lit_norm: np.ndarray
    cad_clahe: np.ndarray
    physical_clahe: np.ndarray
    cad_denoised: np.ndarray
    physical_denoised: np.ndarray
    physical_lab: np.ndarray
    cad_grad_mag: np.ndarray
    physical_grad_mag: np.ndarray
    cad_gx: np.ndarray
    cad_gy: np.ndarray
    physical_gx: np.ndarray
    physical_gy: np.ndarray
    cad_canny: np.ndarray
    physical_canny: np.ndarray
    cad_fg_mask: np.ndarray
    structural_roi_mask: np.ndarray
    host_plate_l_median: float
    host_plate_grad_median: float
    resolution_scale: float = 1.0


def normalize_resolution_pair(
    cad_rgb: np.ndarray,
    physical_rgb: np.ndarray,
    stencil_map: np.ndarray | None = None,
    target_max_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Normalize image resolution proportionally without distorting aspect ratio.

    Masks (if provided) are resized strictly via nearest-neighbor interpolation
    to preserve exact integer ``StencilValue`` IDs.
    """
    if cad_rgb.shape[:2] != physical_rgb.shape[:2]:
        raise ValueError(
            f"CAD shape {cad_rgb.shape[:2]} does not match physical shape {physical_rgb.shape[:2]}."
        )
    h, w = cad_rgb.shape[:2]
    if target_max_dim is None or max(h, w) <= target_max_dim:
        return cad_rgb, physical_rgb, stencil_map, 1.0

    scale = float(target_max_dim) / float(max(h, w))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    cad_res = cv2.resize(cad_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    phys_res = cv2.resize(physical_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    mask_res = resize_mask_nearest(stencil_map, (nw, nh)) if stencil_map is not None else None
    return cad_res, phys_res, mask_res, scale


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to single-channel grayscale."""
    if rgb.ndim == 2:
        return rgb.astype(np.uint8, copy=False)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def normalize_lighting(
    rgb: np.ndarray,
    fg_mask: np.ndarray | None = None,
    sigma: float = 45.0,
) -> np.ndarray:
    """Suppress low-frequency illumination gradients on Lab luminance (Retinex-style)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)

    # Estimate smooth illumination field; downscale for fast large-sigma blur
    h, w = l_chan.shape
    ds = 0.25
    sw, sh = max(16, int(round(w * ds))), max(16, int(round(h * ds)))
    l_small = cv2.resize(l_chan, (sw, sh), interpolation=cv2.INTER_AREA)
    sigma_small = max(3.0, sigma * ds)
    illum_small = cv2.GaussianBlur(l_small, (0, 0), sigmaX=sigma_small, sigmaY=sigma_small)
    illum = cv2.resize(illum_small, (w, h), interpolation=cv2.INTER_LINEAR)
    illum = np.maximum(illum, 12.0)

    if fg_mask is not None and np.any(fg_mask):
        target_mean = float(np.mean(l_chan[fg_mask]))
    else:
        target_mean = float(np.mean(l_chan))
    target_mean = max(40.0, target_mean)

    # Blend 65% normalized luminance + 35% original luminance to preserve genuine dark cavities
    l_eq = np.clip((l_chan / illum) * target_mean, 0.0, 255.0)
    l_out = np.clip(0.65 * l_eq + 0.35 * l_chan, 0.0, 255.0).astype(np.uint8)
    return l_out


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def reduce_noise(
    gray: np.ndarray,
    method: str = "gaussian",
) -> np.ndarray:
    """Suppress high-frequency sensor/JPEG noise while keeping structural edges crisp."""
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    return cv2.GaussianBlur(gray, (5, 5), 1.0)


def extract_gradient_magnitude(
    gray_denoised: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Scharr X/Y derivatives and gradient magnitude."""
    gx = cv2.Scharr(gray_denoised, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray_denoised, cv2.CV_32F, 0, 1) / 16.0
    mag = cv2.magnitude(gx, gy)
    return gx, gy, mag


def detect_canny_edges(
    gray_denoised: np.ndarray,
    roi_mask: np.ndarray | None = None,
    sigma: float = 0.33,
) -> np.ndarray:
    """Run adaptive median-guided Canny edge detection."""
    if roi_mask is not None and np.any(roi_mask):
        vals = gray_denoised[roi_mask]
    else:
        vals = gray_denoised.ravel()
    med = float(np.median(vals)) if vals.size > 0 else 80.0
    med = max(25.0, med)
    lower = int(max(12, min(180, (1.0 - sigma) * med * 0.65)))
    upper = int(min(255, max(lower + 25, (1.0 + sigma) * med * 1.15)))
    return cv2.Canny(gray_denoised, lower, upper)


def build_structural_roi_mask(
    cad_fg_mask: np.ndarray,
    mask_bundle: ParsedMaskBundle,
) -> np.ndarray:
    """Build an alignment ROI anchored on stable assembly structures (excluding small fasteners).

    Individual nuts, bolts, and washers can be missing or moved in physical test
    images, so global registration must anchor on stable structural plates/boxes.
    """
    h, w = cad_fg_mask.shape
    image_area = h * w
    struct_mask = np.zeros((h, w), dtype=bool)

    for comp in mask_bundle.visible_components:
        cat = classify_component_category(comp.spec.name, comp.cleaned_pixel_count, image_area)
        if cat == "structural" and comp.mask is not None:
            struct_mask |= comp.mask

    if not np.any(struct_mask):
        struct_mask = cad_fg_mask.copy()

    # Dilate slightly so outer structural silhouette edges fall cleanly inside the ROI
    dil_k = max(9, int(round(0.015 * max(h, w))) | 1)
    dilated = cv2.dilate(struct_mask.astype(np.uint8), np.ones((dil_k, dil_k), np.uint8)) > 0

    # Subtract interior fastener cutouts + small margin so missing bolts don't pull registration
    fastener_exclusion = np.zeros((h, w), dtype=np.uint8)
    for comp in mask_bundle.visible_components:
        cat = classify_component_category(comp.spec.name, comp.cleaned_pixel_count, image_area)
        if cat != "structural" and comp.mask is not None:
            fastener_exclusion |= comp.mask.astype(np.uint8)

    if np.any(fastener_exclusion):
        exc_k = max(5, int(round(0.006 * max(h, w))) | 1)
        fastener_exclusion = cv2.dilate(fastener_exclusion, np.ones((exc_k, exc_k), np.uint8))
        roi = dilated & (fastener_exclusion == 0)
        if np.any(roi):
            return roi
    return dilated


def compute_hog_vector(gray_patch: np.ndarray) -> np.ndarray:
    """Compute a normalized HOG descriptor on a resized 64x64 patch via scikit-image."""
    resized = cv2.resize(gray_patch, (64, 64), interpolation=cv2.INTER_AREA)
    vec = hog(
        resized,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return vec.astype(np.float32)


def preprocess_pair(
    cad_rgb: np.ndarray,
    physical_rgb: np.ndarray,
    mask_bundle: ParsedMaskBundle,
    config: InspectionConfig | None = None,
) -> PreprocessedPair:
    """Execute the full preprocessing pipeline on a CAD and physical image pair."""
    cfg = config or InspectionConfig()
    cad_norm_rgb, phys_norm_rgb, resized_stencil, res_scale = normalize_resolution_pair(
        cad_rgb,
        physical_rgb,
        stencil_map=mask_bundle.cleaned_stencil_map,
        target_max_dim=cfg.working_max_dim,
    )

    cad_gray = to_grayscale(cad_norm_rgb)
    phys_gray = to_grayscale(phys_norm_rgb)

    if resized_stencil is not None:
        cad_fg_mask = np.any(cad_norm_rgb > 0, axis=2) | (resized_stencil > 0)
    else:
        cad_fg_mask = np.any(cad_norm_rgb > 0, axis=2)

    # Lighting normalization (applied on foreground for CAD, whole image for physical)
    cad_lit_norm = normalize_lighting(cad_norm_rgb, fg_mask=cad_fg_mask, sigma=cfg.lighting_norm_sigma * res_scale)
    cad_lit_norm[~cad_fg_mask] = 0
    phys_lit_norm = normalize_lighting(phys_norm_rgb, fg_mask=None, sigma=cfg.lighting_norm_sigma * res_scale)

    cad_clahe = apply_clahe(cad_lit_norm, clip_limit=cfg.clahe_clip_limit, tile_grid=cfg.clahe_tile_grid)
    cad_clahe[~cad_fg_mask] = 0
    phys_clahe = apply_clahe(phys_lit_norm, clip_limit=cfg.clahe_clip_limit, tile_grid=cfg.clahe_tile_grid)

    cad_denoised = reduce_noise(cad_clahe, method=cfg.denoise_method)
    phys_denoised = reduce_noise(phys_clahe, method=cfg.denoise_method)

    phys_lab = cv2.cvtColor(phys_norm_rgb, cv2.COLOR_RGB2LAB)

    cad_gx, cad_gy, cad_grad_mag = extract_gradient_magnitude(cad_denoised)
    phys_gx, phys_gy, phys_grad_mag = extract_gradient_magnitude(phys_denoised)

    # Structural ROI (built at native mask size, resized with nearest-neighbor if needed)
    raw_struct_roi = build_structural_roi_mask(
        np.any(cad_rgb > 0, axis=2) | (mask_bundle.cleaned_stencil_map > 0),
        mask_bundle,
    )
    if res_scale != 1.0:
        nh, nw = cad_gray.shape
        structural_roi_mask = resize_mask_nearest(raw_struct_roi, (nw, nh))
    else:
        structural_roi_mask = raw_struct_roi

    cad_canny = detect_canny_edges(cad_denoised, roi_mask=cad_fg_mask, sigma=cfg.canny_sigma)
    phys_canny = detect_canny_edges(phys_denoised, roi_mask=structural_roi_mask, sigma=cfg.canny_sigma)

    # Estimate host structural plate baseline (largest visible structural component)
    plate_mask = None
    native_area = cad_rgb.shape[0] * cad_rgb.shape[1]
    for comp in sorted(
        mask_bundle.visible_components,
        key=lambda c: c.cleaned_pixel_count,
        reverse=True,
    ):
        if classify_component_category(comp.spec.name, comp.cleaned_pixel_count, native_area) == "structural":
            plate_mask = comp.mask
            break
    if plate_mask is None and mask_bundle.visible_components:
        plate_mask = mask_bundle.visible_components[0].mask

    if plate_mask is not None and res_scale != 1.0:
        nh, nw = cad_gray.shape
        plate_mask = resize_mask_nearest(plate_mask, (nw, nh))

    if plate_mask is not None and np.any(plate_mask):
        host_l_med = float(np.median(phys_lab[:, :, 0][plate_mask]))
        host_grad_med = float(np.median(phys_grad_mag[plate_mask]))
    else:
        host_l_med = float(np.median(phys_lab[:, :, 0]))
        host_grad_med = float(np.median(phys_grad_mag))

    return PreprocessedPair(
        cad_rgb=cad_norm_rgb,
        physical_rgb=phys_norm_rgb,
        cad_gray=cad_gray,
        physical_gray=phys_gray,
        cad_lit_norm=cad_lit_norm,
        physical_lit_norm=phys_lit_norm,
        cad_clahe=cad_clahe,
        physical_clahe=phys_clahe,
        cad_denoised=cad_denoised,
        physical_denoised=phys_denoised,
        physical_lab=phys_lab,
        cad_grad_mag=cad_grad_mag,
        physical_grad_mag=phys_grad_mag,
        cad_gx=cad_gx,
        cad_gy=cad_gy,
        physical_gx=phys_gx,
        physical_gy=phys_gy,
        cad_canny=cad_canny,
        physical_canny=phys_canny,
        cad_fg_mask=cad_fg_mask,
        structural_roi_mask=structural_roi_mask,
        host_plate_l_median=host_l_med,
        host_plate_grad_median=host_grad_med,
        resolution_scale=res_scale,
    )
