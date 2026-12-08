"""Hybrid multi-cue component presence detector with local search and verified reference support."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

from src.config import InspectionConfig
from src.mask_parser import (
    ComponentCategory,
    ParsedMaskBundle,
    classify_component_category,
)
from src.preprocessing import PreprocessedPair, compute_hog_vector
from src.registration import (
    RegistrationResult,
    warp_binary_mask,
    warp_physical_to_cad,
    warp_stencil_map,
)


ComponentStatus = Literal["PRESENT", "ABSENT", "REVIEW_REQUIRED", "NOT_VISIBLE"]


@dataclass
class ComponentDetectionResult:
    """Complete detection output and evidence breakdown for one listed CAD component."""

    name: str
    unique_id: str
    stencil_value: int
    node_id: int
    category: ComponentCategory
    is_visible: bool
    status: ComponentStatus
    detection_score: float  # Heuristic multi-cue score in [0, 1] (NOT a calibrated probability)
    pixel_area: int
    expected_location: dict[str, Any] | None
    detected_location: dict[str, Any] | None
    bbox: tuple[int, int, int, int] | None
    centroid: tuple[float, float] | None
    displacement_px: tuple[int, int]
    displacement_norm: float
    used_physical_reference: bool
    metrics: dict[str, float]
    explanation: str


@dataclass
class VerifiedPhysicalReference:
    """Verified physical baseline built only from components confirmed PRESENT in reference image."""

    case_id: str
    reference_sample_name: str
    aligned_physical_rgb: np.ndarray
    aligned_clahe: np.ndarray
    aligned_grad_mag: np.ndarray
    verified_stencil_values: set[int]
    reference_scores: dict[int, float]


@dataclass
class InspectionResult:
    """Complete inspection result for one physical test image."""

    case_id: str
    sample_name: str
    resolution: tuple[int, int]
    registration: RegistrationResult
    components: list[ComponentDetectionResult]
    warnings: list[str]
    used_physical_reference: bool = False
    reference_sample_name: str | None = None
    dinov2_active: bool = False

    @property
    def summary_counts(self) -> dict[str, int]:
        counts = {"PRESENT": 0, "ABSENT": 0, "REVIEW_REQUIRED": 0, "NOT_VISIBLE": 0}
        for c in self.components:
            counts[c.status] += 1
        counts["VISIBLE"] = counts["PRESENT"] + counts["ABSENT"] + counts["REVIEW_REQUIRED"]
        counts["TOTAL"] = len(self.components)
        return counts


class _OptionalDinoV2Scorer:
    """Optional pretrained DINOv2 patch embedding similarity (never fails if torch is absent)."""

    def __init__(self) -> None:
        self.available = False
        self.unavailable_reason = ""
        self._model = None
        self._torch = None
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

        if importlib.util.find_spec("torch") is None:
            self.unavailable_reason = "PyTorch not installed; optional DINOv2 cue skipped."
            return

        try:
            import torch  # type: ignore

            self._torch = torch
            self._model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
            self._model.eval()
            self.available = True
        except Exception as exc:  # pragma: no cover - environment/network dependent
            self.unavailable_reason = f"DINOv2 unavailable ({exc}); skipped."

    def cosine_similarity(self, patch_a_rgb: np.ndarray, patch_b_rgb: np.ndarray) -> float | None:
        if not self.available or self._model is None or self._torch is None:
            return None
        if patch_a_rgb.size == 0 or patch_b_rgb.size == 0:
            return None

        def _prep(img: np.ndarray) -> Any:
            resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            normed = (resized - self._mean) / self._std
            tensor = self._torch.from_numpy(normed.transpose(2, 0, 1)).unsqueeze(0)
            return tensor

        with self._torch.no_grad():
            ea = self._model(_prep(patch_a_rgb))
            eb = self._model(_prep(patch_b_rgb))
            ea = ea / (ea.norm(dim=-1, keepdim=True) + 1e-8)
            eb = eb / (eb.norm(dim=-1, keepdim=True) + 1e-8)
            sim = float((ea * eb).sum().item())
        return float(np.clip((sim + 1.0) / 2.0, 0.0, 1.0))


def _shift_patch(patch: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate a patch by (-dx, -dy) so shifted physical features align under the mask."""
    if dx == 0 and dy == 0:
        return patch
    h, w = patch.shape[:2]
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(patch, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def _safe_ssim(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """Compute SSIM normalized into [0, 1] on same-sized grayscale patches."""
    if patch_a.shape != patch_b.shape or min(patch_a.shape[:2]) < 7:
        return 0.5
    win = min(7, min(patch_a.shape[:2]))
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return 0.5
    val = float(skimage_ssim(patch_a, patch_b, data_range=255, win_size=win))
    return float(np.clip((val + 1.0) / 2.0, 0.0, 1.0))


def _contour_shape_similarity(
    cad_mask_patch: np.ndarray,
    phys_grad_patch: np.ndarray,
    ref_grad: float,
) -> float:
    """Compare CAD component contour shape vs dominant physical gradient contour via Hu moments."""
    cad_cnts, _ = cv2.findContours(
        cad_mask_patch.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cad_cnts:
        return 0.5
    cad_main = max(cad_cnts, key=cv2.contourArea)
    if cv2.contourArea(cad_main) < 20:
        return 0.5

    thresh = max(4.0, ref_grad * 2.8)
    edge_bin = (phys_grad_patch >= thresh).astype(np.uint8)
    edge_closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    phys_cnts, _ = cv2.findContours(edge_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not phys_cnts:
        return 0.1

    phys_main = max(phys_cnts, key=cv2.contourArea)
    if cv2.contourArea(phys_main) < 12:
        return 0.1

    dist = float(cv2.matchShapes(cad_main, phys_main, cv2.CONTOURS_MATCH_I1, 0.0))
    return float(np.clip(1.0 / (1.0 + dist), 0.0, 1.0))


def _local_orb_feature_score(
    cad_patch: np.ndarray,
    phys_patch: np.ndarray,
    ref_patch: np.ndarray | None = None,
) -> float:
    """Evaluate local ORB keypoint support & descriptor matching inside the component ROI."""
    if min(phys_patch.shape[:2]) < 24:
        return 0.5
    orb = cv2.ORB_create(nfeatures=120, fastThreshold=10)
    kp_p, des_p = orb.detectAndCompute(phys_patch, None)
    if des_p is None or len(kp_p) == 0:
        return 0.0

    # Compare against verified physical reference if available, else CAD patch
    tmpl = ref_patch if ref_patch is not None else cad_patch
    kp_t, des_t = orb.detectAndCompute(tmpl, None)
    if des_t is None or len(kp_t) < 2:
        return float(np.clip(len(kp_p) / 20.0, 0.0, 0.75))

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_t, des_p)
    good = [m for m in matches if m.distance <= 55.0]
    match_ratio = len(good) / float(max(1, min(len(kp_t), len(kp_p))))
    kp_density = min(1.0, len(kp_p) / 18.0)
    return float(np.clip(0.5 * kp_density + 0.5 * min(1.0, match_ratio * 2.0), 0.0, 1.0))


def _local_template_search(
    search_grad_roi: np.ndarray,
    tmpl_grad_patch: np.ndarray,
    tmpl_mask_patch: np.ndarray,
    pad_left: int,
    pad_top: int,
) -> tuple[int, int, float, float]:
    """Run OpenCV TM_CCOEFF_NORMED local template matching around the expected location.

    Returns ``(dx, dy, zero_shift_ncc, peak_ncc)`` where ``(dx, dy)`` is the shift
    in pixels of the physical peak relative to the CAD template origin.
    """
    th, tw = tmpl_grad_patch.shape
    sh, sw = search_grad_roi.shape
    if sh < th or sw < tw or th < 8 or tw < 8:
        return 0, 0, 0.0, 0.0

    # Downsample slightly if large for speed
    scale = 1.0
    if max(sh, sw) > 220:
        scale = 220.0 / float(max(sh, sw))
        nw_s, nh_s = max(16, int(round(sw * scale))), max(16, int(round(sh * scale)))
        nw_t, nh_t = max(8, int(round(tw * scale))), max(8, int(round(th * scale)))
        if nh_s <= nh_t or nw_s <= nw_t:
            return 0, 0, 0.0, 0.0
        srch = cv2.resize(search_grad_roi, (nw_s, nh_s), interpolation=cv2.INTER_AREA).astype(np.float32)
        tmpl = cv2.resize(tmpl_grad_patch, (nw_t, nh_t), interpolation=cv2.INTER_AREA).astype(np.float32)
        m_u8 = cv2.resize(tmpl_mask_patch.astype(np.uint8), (nw_t, nh_t), interpolation=cv2.INTER_NEAREST) > 0
        ox0 = int(round(pad_left * scale))
        oy0 = int(round(pad_top * scale))
    else:
        srch = search_grad_roi.astype(np.float32)
        tmpl = tmpl_grad_patch.astype(np.float32)
        m_u8 = tmpl_mask_patch > 0
        ox0, oy0 = pad_left, pad_top

    tmpl_masked = tmpl * m_u8.astype(np.float32)
    if float(np.std(tmpl_masked)) < 1e-5:
        return 0, 0, 0.0, 0.0

    res_map = cv2.matchTemplate(srch, tmpl_masked, cv2.TM_CCOEFF_NORMED)
    ry, rx = np.clip(oy0, 0, res_map.shape[0] - 1), np.clip(ox0, 0, res_map.shape[1] - 1)
    zero_ncc = float(np.clip(res_map[ry, rx], 0.0, 1.0))

    _, max_val, _, max_loc = cv2.minMaxLoc(res_map)
    dx_s = int(max_loc[0] - ox0)
    dy_s = int(max_loc[1] - oy0)
    dx = int(round(dx_s / scale))
    dy = int(round(dy_s / scale))
    return dx, dy, zero_ncc, float(np.clip(max_val, 0.0, 1.0))


def _score_structural_component(
    warped_mask: np.ndarray,
    prep: PreprocessedPair,
) -> tuple[float, dict[str, float], str]:
    """Verify large structural plates/boxes via boundary edge recall, SSIM, and surface coherence."""
    ys, xs = np.where(warped_mask)
    if len(xs) == 0:
        return 0.0, {"edge_correspondence": 0.0}, "Warped structural mask fell outside frame."

    u8 = warped_mask.astype(np.uint8)
    k = np.ones((5, 5), np.uint8)
    boundary = (cv2.dilate(u8, k) - cv2.erode(u8, k)) > 0

    x1, y1 = max(0, int(xs.min()) - 5), max(0, int(ys.min()) - 5)
    x2, y2 = min(prep.cad_gray.shape[1], int(xs.max()) + 6), min(prep.cad_gray.shape[0], int(ys.max()) + 6)

    b_patch = boundary[y1:y2, x1:x2]
    cad_g = prep.cad_grad_mag[y1:y2, x1:x2]
    phys_g = prep.physical_grad_mag[y1:y2, x1:x2]

    cad_edge_thresh = max(3.0, float(np.percentile(cad_g[b_patch], 40))) if np.any(b_patch) else 5.0
    phys_edge_thresh = max(3.0, prep.host_plate_grad_median * 2.2)

    cad_edges = b_patch & (cad_g >= cad_edge_thresh)
    if np.any(cad_edges):
        phys_edge_bin = (phys_g >= phys_edge_thresh).astype(np.uint8)
        phys_edge_tol = cv2.dilate(phys_edge_bin, np.ones((9, 9), np.uint8)) > 0
        edge_recall = float((cad_edges & phys_edge_tol).sum()) / float(cad_edges.sum())
    else:
        edge_recall = 0.5

    # Gradient orientation alignment along structural edges (polarity-invariant |cos|)
    if np.any(cad_edges):
        cgx = prep.cad_gx[y1:y2, x1:x2][cad_edges]
        cgy = prep.cad_gy[y1:y2, x1:x2][cad_edges]
        pgx = prep.physical_gx[y1:y2, x1:x2][cad_edges]
        pgy = prep.physical_gy[y1:y2, x1:x2][cad_edges]
        dot = np.abs(cgx * pgx + cgy * pgy)
        denom = np.hypot(cgx, cgy) * np.hypot(pgx, pgy) + 1e-6
        grad_orient_sim = float(np.mean(dot / denom))
    else:
        grad_orient_sim = 0.5

    # Downsampled structural SSIM on bounding box
    cad_sub = cv2.resize(prep.cad_clahe[y1:y2, x1:x2], (128, 128), interpolation=cv2.INTER_AREA)
    phys_sub = cv2.resize(prep.physical_clahe[y1:y2, x1:x2], (128, 128), interpolation=cv2.INTER_AREA)
    ssim_val = _safe_ssim(cad_sub, phys_sub)

    l_vals = prep.physical_lab[:, :, 0][warped_mask]
    l_std = float(np.std(l_vals)) if l_vals.size > 0 else 0.0
    coherence_score = float(np.clip(1.0 - max(0.0, l_std - 35.0) / 50.0, 0.2, 1.0))

    score = float(
        np.clip(
            0.55 * edge_recall
            + 0.20 * coherence_score
            + 0.15 * grad_orient_sim
            + 0.10 * ssim_val,
            0.0,
            1.0,
        )
    )
    metrics = {
        "edge_correspondence": round(edge_recall, 4),
        "grad_orient_sim": round(grad_orient_sim, 4),
        "ssim": round(ssim_val, 4),
        "surface_coherence": round(coherence_score, 4),
        "interior_l_std": round(l_std, 2),
    }
    explanation = (
        f"Structural boundary edge recall={edge_recall:.2f}, grad_orient={grad_orient_sim:.2f}, "
        f"surface_coherence={coherence_score:.2f}."
    )
    return score, metrics, explanation


def _compute_hybrid_component_evidence(
    mask_patch: np.ndarray,
    cad_clahe_patch: np.ndarray,
    phys_clahe_patch: np.ndarray,
    phys_lab_patch: np.ndarray,
    cad_grad_patch: np.ndarray,
    phys_grad_patch: np.ndarray,
    cad_gx_patch: np.ndarray,
    cad_gy_patch: np.ndarray,
    phys_gx_patch: np.ndarray,
    phys_gy_patch: np.ndarray,
    template_ncc: float,
    host_l_med: float,
    host_grad_med: float,
    category: ComponentCategory,
    ref_clahe_patch: np.ndarray | None = None,
    ref_grad_patch: np.ndarray | None = None,
    dino_sim: float | None = None,
) -> dict[str, float]:
    """Compute all 9 complementary CV evidence cues inside a component mask patch."""
    m = mask_patch > 0
    if not np.any(m):
        return {"detection_score": 0.0}

    area = int(m.sum())
    erode_r = max(2, int(round(0.22 * np.sqrt(area / np.pi))))
    core_k = np.ones((2 * erode_r + 1, 2 * erode_r + 1), np.uint8)
    core = cv2.erode(m.astype(np.uint8), core_k) > 0
    if not np.any(core):
        core = m

    ref_l = host_l_med
    ref_grad = max(1.0, host_grad_med)

    grad_vals = phys_grad_patch[m]
    grad_core = phys_grad_patch[core]
    cad_grad_vals = cad_grad_patch[m]
    l_vals = phys_lab_patch[:, :, 0][m].astype(np.float32)
    l_core = phys_lab_patch[:, :, 0][core].astype(np.float32)

    # Bounding crop strictly around mask_patch for SSIM/HOG/Contour
    ys, xs = np.where(m)
    py1, py2 = int(ys.min()), int(ys.max()) + 1
    px1, px2 = int(xs.min()), int(xs.max()) + 1

    cad_box_c = cad_clahe_patch[py1:py2, px1:px2]
    phys_box_c = phys_clahe_patch[py1:py2, px1:px2]
    m_box = m[py1:py2, px1:px2]

    # 1. Structural Similarity (SSIM)
    ssim_cad = _safe_ssim(cad_box_c, phys_box_c)

    # 2. Edge Correspondence (CAD edge recall & active edge density)
    cad_e_thresh = max(3.5, float(np.percentile(cad_grad_vals, 60)))
    phys_e_thresh = max(5.0, ref_grad * 3.0)
    cad_edges_m = m & (cad_grad_patch >= cad_e_thresh)
    phys_edges_tol = cv2.dilate((phys_grad_patch >= phys_e_thresh).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edge_recall = float((cad_edges_m & phys_edges_tol).sum()) / float(max(1, cad_edges_m.sum()))
    edge_density = float((grad_vals >= phys_e_thresh).mean())
    mean_grad = float(np.mean(grad_vals))
    edge_score = float(
        np.clip(
            0.40 * edge_recall
            + 0.30 * (mean_grad / (ref_grad * 8.0))
            + 0.30 * min(1.0, edge_density / 0.30),
            0.0,
            1.0,
        )
    )

    # 3. Gradient Orientation Similarity (polarity-invariant |cos| + HOG cosine)
    cgx, cgy = cad_gx_patch[m], cad_gy_patch[m]
    pgx, pgy = phys_gx_patch[m], phys_gy_patch[m]
    c_mag = np.hypot(cgx, cgy)
    p_mag = np.hypot(pgx, pgy)
    valid_g = c_mag > 2.0
    if np.any(valid_g):
        orient_cos = float(
            np.mean(np.abs(cgx[valid_g] * pgx[valid_g] + cgy[valid_g] * pgy[valid_g]) / (c_mag[valid_g] * p_mag[valid_g] + 1e-6))
        )
    else:
        orient_cos = 0.5

    if cad_box_c.shape[0] >= 8 and cad_box_c.shape[1] >= 8:
        h_cad = compute_hog_vector(cad_box_c)
        h_phys = compute_hog_vector(phys_box_c)
        hog_cos = float(
            np.clip(np.dot(h_cad, h_phys) / (float(np.linalg.norm(h_cad) * np.linalg.norm(h_phys)) + 1e-6), 0.0, 1.0)
        )
    else:
        hog_cos = 0.5
    grad_orient_sim = float(0.45 * orient_cos + 0.55 * hog_cos)

    # 4. Contour & Shape Matching
    contour_sim = _contour_shape_similarity(m_box, phys_grad_patch[py1:py2, px1:px2], ref_grad)

    # 5. Local Template Matching (passed from local search)
    tmpl_score = float(np.clip(template_ncc, 0.0, 1.0))

    # 6. Local Feature Matching (ORB)
    ref_box_c = ref_clahe_patch[py1:py2, px1:px2] if ref_clahe_patch is not None else None
    local_feat_score = _local_orb_feature_score(cad_box_c, phys_box_c, ref_patch=ref_box_c)

    # 7. Texture & Appearance Descriptors (Denoised Core Laplacian + Lab Contrast + Specular)
    flat_thresh = max(1.2, ref_grad * 1.15)
    flat_core_frac = float((grad_core < flat_thresh).mean())
    phys_smooth = cv2.GaussianBlur(phys_clahe_patch, (5, 5), 1.2)
    lap = np.abs(cv2.Laplacian(phys_smooth, cv2.CV_32F, ksize=3))
    lap_core_mean = float(np.mean(lap[core]))
    lap_denom = max(10.0, ref_grad * 4.5)
    lap_score = float(np.clip((lap_core_mean / lap_denom) * (1.0 - 0.5 * flat_core_frac), 0.0, 1.0))

    bright_frac = float((l_vals > ref_l + 20.0).mean())
    bright_core_frac = float((l_core > ref_l + 20.0).mean())
    l_iqr = float(np.percentile(l_vals, 90) - np.percentile(l_vals, 10))
    appearance_score = float(
        np.clip(0.55 * (l_iqr / 45.0) + 0.45 * min(1.0, bright_frac / 0.16), 0.0, 1.0)
    )
    texture_appearance = float(0.45 * lap_score + 0.55 * appearance_score)

    # 8. Foreground vs. Background / Empty-Hole Evidence (brightness-shift invariant)
    dark_thresh = min(ref_l - 12.0, ref_l * 0.87)
    dark_core_frac = float((l_core < dark_thresh).mean())
    l_core_med = float(np.median(l_core))
    is_dark_occluded = (dark_core_frac > 0.38 or l_core_med < ref_l - 10.0) and bright_frac < 0.05
    is_empty_hole = (
        category == "fastener"
        and bright_frac < 0.08
        and bright_core_frac < 0.03
        and flat_core_frac > 0.25
        and mean_grad < ref_grad * 6.5
    )

    # Optional verified physical reference similarity
    ref_sim = None
    if ref_clahe_patch is not None and ref_grad_patch is not None:
        ref_ssim = _safe_ssim(ref_box_c, phys_box_c)
        rg = ref_grad_patch[m]
        pg = phys_grad_patch[m]
        if float(np.std(rg)) > 1e-5 and float(np.std(pg)) > 1e-5:
            rg_corr = float(np.corrcoef(rg, pg)[0, 1])
            rg_corr = 0.0 if np.isnan(rg_corr) else float(np.clip((rg_corr + 1.0) / 2.0, 0.0, 1.0))
        else:
            rg_corr = 0.5
        ref_sim = float(0.55 * ref_ssim + 0.45 * rg_corr)

    # 9. Heuristic weighted fusion (CAD-to-Real core cues + optional verified reference & DINOv2)
    cad_only_score = (
        0.26 * edge_score
        + 0.24 * texture_appearance
        + 0.15 * grad_orient_sim
        + 0.12 * contour_sim
        + 0.10 * tmpl_score
        + 0.07 * ssim_cad
        + 0.06 * local_feat_score
    )
    if ref_sim is not None:
        detection_score = 0.72 * cad_only_score + 0.28 * ref_sim
    else:
        detection_score = cad_only_score

    if dino_sim is not None:
        detection_score = 0.85 * detection_score + 0.15 * dino_sim

    hole_penalty = 0.0
    if is_dark_occluded:
        hole_penalty = 0.35
        detection_score = max(0.0, detection_score - hole_penalty)
    elif is_empty_hole:
        hole_penalty = 0.30
        detection_score = max(0.0, detection_score - hole_penalty)

    if flat_core_frac > 0.85 and mean_grad < max(1.5, ref_grad * 1.45) and bright_frac < 0.05:
        detection_score = min(detection_score, 0.20)

    out: dict[str, float] = {
        "detection_score": round(float(np.clip(detection_score, 0.0, 1.0)), 4),
        "cad_only_score": round(float(np.clip(cad_only_score, 0.0, 1.0)), 4),
        "ssim": round(ssim_cad, 4),
        "edge_correspondence": round(edge_score, 4),
        "edge_recall": round(edge_recall, 4),
        "grad_orient_sim": round(grad_orient_sim, 4),
        "hog_cosine": round(hog_cos, 4),
        "contour_shape_sim": round(contour_sim, 4),
        "template_match_ncc": round(tmpl_score, 4),
        "local_feature_sim": round(local_feat_score, 4),
        "texture_appearance": round(texture_appearance, 4),
        "flat_core_frac": round(flat_core_frac, 4),
        "bright_frac": round(bright_frac, 4),
        "dark_core_frac": round(dark_core_frac, 4),
        "hole_penalty": round(hole_penalty, 4),
        "mean_grad": round(mean_grad, 2),
        "cad_mean_grad": round(float(np.mean(cad_grad_vals)), 2),
    }
    if ref_sim is not None:
        out["verified_ref_sim"] = round(ref_sim, 4)
    if dino_sim is not None:
        out["dinov2_cosine"] = round(dino_sim, 4)
    return out


def build_verified_physical_reference(
    ref_loaded_case_id: str,
    ref_sample_name: str,
    prep: PreprocessedPair,
    mask_bundle: ParsedMaskBundle,
    reg: RegistrationResult,
    config: InspectionConfig,
) -> VerifiedPhysicalReference:
    """Run CAD-only detection on a physical reference image and verify which parts are truly PRESENT."""
    cad_only_cfg = InspectionConfig(**{**config.__dict__, "use_verified_reference": False})
    ref_result = detect_components(
        case_id=ref_loaded_case_id,
        sample_name=ref_sample_name,
        prep=prep,
        mask_bundle=mask_bundle,
        registration=reg,
        config=cad_only_cfg,
        verified_reference=None,
    )

    verified_svs: set[int] = set()
    ref_scores: dict[int, float] = {}
    for comp_res in ref_result.components:
        if comp_res.status == "PRESENT" and comp_res.detection_score >= config.reference_verify_threshold:
            verified_svs.add(comp_res.stencil_value)
            ref_scores[comp_res.stencil_value] = comp_res.detection_score

    # Warp the verified physical reference into the CAD frame so coordinates match directly
    aligned_rgb = warp_physical_to_cad(prep.physical_rgb, reg)
    if reg.applied:
        h, w = prep.cad_gray.shape
        aligned_clahe = cv2.warpAffine(
            prep.physical_clahe, reg.phys_to_cad_matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
        )
        aligned_grad = cv2.warpAffine(
            prep.physical_grad_mag, reg.phys_to_cad_matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
    else:
        aligned_clahe = prep.physical_clahe
        aligned_grad = prep.physical_grad_mag

    return VerifiedPhysicalReference(
        case_id=ref_loaded_case_id,
        reference_sample_name=ref_sample_name,
        aligned_physical_rgb=aligned_rgb,
        aligned_clahe=aligned_clahe,
        aligned_grad_mag=aligned_grad,
        verified_stencil_values=verified_svs,
        reference_scores=ref_scores,
    )


def detect_components(
    case_id: str,
    sample_name: str,
    prep: PreprocessedPair,
    mask_bundle: ParsedMaskBundle,
    registration: RegistrationResult,
    config: InspectionConfig | None = None,
    warnings: list[str] | None = None,
    verified_reference: VerifiedPhysicalReference | None = None,
) -> InspectionResult:
    """Evaluate every component in ``0000.json`` as PRESENT, ABSENT, REVIEW_REQUIRED, or NOT_VISIBLE."""
    cfg = config or InspectionConfig()
    h, w = prep.cad_gray.shape
    image_area = h * w
    diag = float(np.hypot(w, h))
    max_disp_px = cfg.max_displacement_ratio * diag
    review_disp_px = cfg.displacement_review_ratio * diag

    warn_list = list(warnings or [])
    dino_scorer: _OptionalDinoV2Scorer | None = None
    if cfg.use_dinov2:
        dino_scorer = _OptionalDinoV2Scorer()
        if not dino_scorer.available and dino_scorer.unavailable_reason:
            warn_list.append(dino_scorer.unavailable_reason)

    warped_stencil = (
        warp_stencil_map(mask_bundle.cleaned_stencil_map, registration.warp_matrix)
        if registration.applied
        else mask_bundle.cleaned_stencil_map
    )

    # Warp verified physical reference (stored in CAD coords) into target physical coords
    ref_in_phys_clahe = None
    ref_in_phys_grad = None
    if verified_reference is not None:
        if registration.applied:
            ref_in_phys_clahe = cv2.warpAffine(
                verified_reference.aligned_clahe,
                registration.warp_matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT101,
            )
            ref_in_phys_grad = cv2.warpAffine(
                verified_reference.aligned_grad_mag,
                registration.warp_matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        else:
            ref_in_phys_clahe = verified_reference.aligned_clahe
            ref_in_phys_grad = verified_reference.aligned_grad_mag

    results: list[ComponentDetectionResult] = []

    for comp in mask_bundle.components:
        spec = comp.spec
        if not comp.is_visible:
            cat = classify_component_category(spec.name, 0, image_area)
            results.append(
                ComponentDetectionResult(
                    name=spec.name,
                    unique_id=comp.unique_id,
                    stencil_value=spec.stencil_value,
                    node_id=spec.node_id,
                    category=cat,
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
                    metrics={"raw_mask_pixels": float(comp.raw_pixel_count)},
                    explanation=f"Marked NOT_VISIBLE ({comp.visibility_reason}; raw_pixels={comp.raw_pixel_count}).",
                )
            )
            continue

        warped_mask = (
            warp_binary_mask(comp.mask, registration.warp_matrix)
            if registration.applied
            else comp.mask
        )
        ys, xs = np.where(warped_mask)
        if len(xs) == 0:
            cat = classify_component_category(spec.name, comp.cleaned_pixel_count, image_area)
            results.append(
                ComponentDetectionResult(
                    name=spec.name,
                    unique_id=comp.unique_id,
                    stencil_value=spec.stencil_value,
                    node_id=spec.node_id,
                    category=cat,
                    is_visible=True,
                    status="REVIEW_REQUIRED",
                    detection_score=0.0,
                    pixel_area=0,
                    expected_location={
                        "bbox": list(comp.bbox) if comp.bbox else None,
                        "centroid": [round(comp.centroid[0], 1), round(comp.centroid[1], 1)] if comp.centroid else None,
                    },
                    detected_location=None,
                    bbox=comp.bbox,
                    centroid=comp.centroid,
                    displacement_px=(0, 0),
                    displacement_norm=0.0,
                    used_physical_reference=False,
                    metrics={},
                    explanation="Component warped outside physical image frame; flagged REVIEW_REQUIRED.",
                )
            )
            continue

        area = int(len(xs))
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        centroid = (float(xs.mean()), float(ys.mean()))
        expected_loc = {
            "bbox": list(bbox),
            "centroid": [round(centroid[0], 1), round(centroid[1], 1)],
        }
        cat = classify_component_category(spec.name, area, image_area)

        if cat == "structural":
            score, metrics, explanation = _score_structural_component(warped_mask, prep)
            if score >= cfg.present_score_threshold:
                status: ComponentStatus = "PRESENT"
                det_loc: dict[str, Any] | None = {
                    "bbox": list(bbox),
                    "centroid": [round(centroid[0], 1), round(centroid[1], 1)],
                    "displacement_px": [0, 0],
                    "displacement_norm": 0.0,
                }
            elif score <= cfg.absent_score_threshold:
                status = "ABSENT"
                det_loc = None
            else:
                status = "REVIEW_REQUIRED"
                det_loc = None

            results.append(
                ComponentDetectionResult(
                    name=spec.name,
                    unique_id=comp.unique_id,
                    stencil_value=spec.stencil_value,
                    node_id=spec.node_id,
                    category=cat,
                    is_visible=True,
                    status=status,
                    detection_score=round(score, 4),
                    pixel_area=area,
                    expected_location=expected_loc,
                    detected_location=det_loc,
                    bbox=bbox,
                    centroid=centroid,
                    displacement_px=(0, 0),
                    displacement_norm=0.0,
                    used_physical_reference=False,
                    metrics=metrics,
                    explanation=explanation,
                )
            )
            continue

        # Fastener or washer: local ROI with bounded shift search around expected location
        eq_radius = float(np.sqrt(area / np.pi))
        search_r = min(
            cfg.local_search_max_px,
            max(12, int(round(cfg.local_search_radius_factor * eq_radius))),
        )
        pad = search_r + max(18, int(round(0.35 * eq_radius)))
        x1 = max(0, bbox[0] - pad)
        y1 = max(0, bbox[1] - pad)
        x2 = min(w, bbox[2] + pad)
        y2 = min(h, bbox[3] + pad)

        m_patch = warped_mask[y1:y2, x1:x2]
        stencil_patch = warped_stencil[y1:y2, x1:x2]

        outer_dil = cv2.dilate(m_patch.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        border_strip = outer_dil & (~m_patch)
        bg_contact_frac = (
            float((stencil_patch[border_strip] == 0).mean()) if np.any(border_strip) else 0.0
        )

        # Component sub-bbox inside the padded ROI for template matching
        c_x1, c_y1 = bbox[0] - x1, bbox[1] - y1
        c_x2, c_y2 = bbox[2] - x1, bbox[3] - y1
        tmpl_m_sub = m_patch[c_y1:c_y2, c_x1:c_x2]

        cad_clahe_p = prep.cad_clahe[y1:y2, x1:x2]
        phys_clahe_p = prep.physical_clahe[y1:y2, x1:x2]
        phys_lab_p = prep.physical_lab[y1:y2, x1:x2]
        phys_grad_p = prep.physical_grad_mag[y1:y2, x1:x2]
        cad_grad_p = prep.cad_grad_mag[y1:y2, x1:x2]
        cad_gx_p = prep.cad_gx[y1:y2, x1:x2]
        cad_gy_p = prep.cad_gy[y1:y2, x1:x2]
        phys_gx_p = prep.physical_gx[y1:y2, x1:x2]
        phys_gy_p = prep.physical_gy[y1:y2, x1:x2]

        # Verified physical reference patch warped consistently into current physical ROI coords
        use_ref = (
            verified_reference is not None
            and cfg.use_verified_reference
            and spec.stencil_value in verified_reference.verified_stencil_values
            and ref_in_phys_clahe is not None
            and ref_in_phys_grad is not None
        )
        ref_clahe_p = ref_in_phys_clahe[y1:y2, x1:x2] if use_ref and ref_in_phys_clahe is not None else None
        ref_grad_p = ref_in_phys_grad[y1:y2, x1:x2] if use_ref and ref_in_phys_grad is not None else None

        # Optional DINOv2 similarity (use CAD bbox on CAD image, warped bbox on Physical image)
        dino_sim = None
        if dino_scorer is not None and dino_scorer.available and comp.bbox is not None:
            cb = comp.bbox
            dino_sim = dino_scorer.cosine_similarity(
                prep.cad_rgb[cb[1]:cb[3], cb[0]:cb[2]],
                prep.physical_rgb[bbox[1]:bbox[3], bbox[0]:bbox[2]],
            )

        # Local template search (prefer verified physical ref template if available, else CAD gradient)
        tmpl_grad_sub = (
            ref_grad_p[c_y1:c_y2, c_x1:c_x2]
            if (use_ref and ref_grad_p is not None)
            else cad_grad_p[c_y1:c_y2, c_x1:c_x2]
        )
        dx, dy, zero_ncc, peak_ncc = _local_template_search(
            search_grad_roi=phys_grad_p,
            tmpl_grad_patch=tmpl_grad_sub,
            tmpl_mask_patch=tmpl_m_sub,
            pad_left=c_x1,
            pad_top=c_y1,
        )
        disp_norm = float(np.hypot(dx, dy))

        # Strict (0, 0) evidence (allow small-residual template match within 10 px)
        strict_tmpl_ncc = peak_ncc if disp_norm <= 10.0 else zero_ncc
        strict_metrics = _compute_hybrid_component_evidence(
            mask_patch=m_patch,
            cad_clahe_patch=cad_clahe_p,
            phys_clahe_patch=phys_clahe_p,
            phys_lab_patch=phys_lab_p,
            cad_grad_patch=cad_grad_p,
            phys_grad_patch=phys_grad_p,
            cad_gx_patch=cad_gx_p,
            cad_gy_patch=cad_gy_p,
            phys_gx_patch=phys_gx_p,
            phys_gy_patch=phys_gy_p,
            template_ncc=strict_tmpl_ncc,
            host_l_med=prep.host_plate_l_median,
            host_grad_med=prep.host_plate_grad_median,
            category=cat,
            ref_clahe_patch=ref_clahe_p,
            ref_grad_patch=ref_grad_p,
            dino_sim=dino_sim,
        )
        strict_score = strict_metrics["detection_score"]

        # Shifted evidence at local template peak (dx, dy)
        if dx != 0 or dy != 0:
            shifted_metrics = _compute_hybrid_component_evidence(
                mask_patch=m_patch,
                cad_clahe_patch=cad_clahe_p,
                phys_clahe_patch=_shift_patch(phys_clahe_p, dx, dy),
                phys_lab_patch=_shift_patch(phys_lab_p, dx, dy),
                cad_grad_patch=cad_grad_p,
                phys_grad_patch=_shift_patch(phys_grad_p, dx, dy),
                cad_gx_patch=cad_gx_p,
                cad_gy_patch=cad_gy_p,
                phys_gx_patch=_shift_patch(phys_gx_p, dx, dy),
                phys_gy_patch=_shift_patch(phys_gy_p, dx, dy),
                template_ncc=peak_ncc,
                host_l_med=prep.host_plate_l_median,
                host_grad_med=prep.host_plate_grad_median,
                category=cat,
                ref_clahe_patch=ref_clahe_p,
                ref_grad_patch=ref_grad_p,
                dino_sim=dino_sim,
            )
        else:
            shifted_metrics = strict_metrics

        shifted_score = shifted_metrics["detection_score"]
        strict_metrics["shifted_score"] = shifted_score
        strict_metrics["peak_template_ncc"] = round(peak_ncc, 4)
        strict_metrics["bg_contact_frac"] = round(bg_contact_frac, 4)

        area_ratio = area / float(image_area)
        is_silhouette_edge = bg_contact_frac > 0.35 and area_ratio < 0.0005
        has_absence_evidence = strict_metrics.get("hole_penalty", 0.0) > 0.0

        # Check for genuine spatial displacement when physical ref or template peak shifts noticeably
        ncc_gain = peak_ncc - zero_ncc
        is_displaced = (
            not has_absence_evidence
            and disp_norm > review_disp_px
            and shifted_score >= cfg.present_score_threshold
            and (
                strict_score < cfg.present_score_threshold
                or (use_ref and ncc_gain > 0.14 and disp_norm > 0.25 * eq_radius)
            )
        )

        if is_displaced:
            status = "REVIEW_REQUIRED"
            det_score = shifted_score
            det_loc = {
                "bbox": [bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy],
                "centroid": [round(centroid[0] + dx, 1), round(centroid[1] + dy, 1)],
                "displacement_px": [dx, dy],
                "displacement_norm": round(disp_norm, 1),
            }
            explanation = (
                f"Displaced/misaligned component detected at offset ({dx}, {dy}) px "
                f"(zero_ncc={zero_ncc:.2f}, peak_ncc={peak_ncc:.2f}, shifted_score={shifted_score:.2f}); "
                "flagged REVIEW_REQUIRED."
            )
        elif strict_score >= cfg.present_score_threshold:
            tiny_border_uncertain = (
                bg_contact_frac > 0.50
                and area_ratio < 0.0004
                and strict_metrics.get("contour_shape_sim", 1.0) < 0.55
            )
            if tiny_border_uncertain or (
                is_silhouette_edge and strict_metrics.get("bright_frac", 0.0) < 0.12 and strict_score < 0.68
            ):
                status = "REVIEW_REQUIRED"
                det_score = strict_score
                det_loc = {
                    "bbox": list(bbox),
                    "centroid": [round(centroid[0], 1), round(centroid[1], 1)],
                    "displacement_px": [0, 0],
                    "displacement_norm": 0.0,
                }
                explanation = (
                    f"Tiny silhouette-edge part with weak contour match / high background contact "
                    f"(score={strict_score:.2f}, bg_contact={bg_contact_frac:.2f}); "
                    "flagged REVIEW_REQUIRED due to perspective occlusion risk."
                )
            else:
                status = "PRESENT"
                det_score = strict_score
                det_loc = {
                    "bbox": list(bbox),
                    "centroid": [round(centroid[0], 1), round(centroid[1], 1)],
                    "displacement_px": [0, 0],
                    "displacement_norm": 0.0,
                }
                explanation = (
                    f"Consistent physical evidence at expected location (score={strict_score:.2f}, "
                    f"edge={strict_metrics['edge_correspondence']:.2f}, tex={strict_metrics['texture_appearance']:.2f})."
                )
        elif (
            not has_absence_evidence
            and shifted_score >= cfg.present_score_threshold
            and disp_norm <= min(max_disp_px, 0.35 * eq_radius)
        ):
            status = "PRESENT"
            det_score = shifted_score
            det_loc = {
                "bbox": [bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy],
                "centroid": [round(centroid[0] + dx, 1), round(centroid[1] + dy, 1)],
                "displacement_px": [dx, dy],
                "displacement_norm": round(disp_norm, 1),
            }
            explanation = (
                f"Present within local search tolerance ({dx}, {dy}) px "
                f"(shifted_score={shifted_score:.2f})."
            )
        elif strict_score <= cfg.absent_score_threshold and (
            has_absence_evidence or shifted_score <= cfg.absent_score_threshold
        ):
            if is_silhouette_edge:
                status = "REVIEW_REQUIRED"
                det_score = max(strict_score, shifted_score)
                det_loc = None
                explanation = (
                    f"Low score ({strict_score:.2f}) on tiny silhouette-edge component; "
                    "not classified ABSENT automatically due to perspective occlusion risk."
                )
            else:
                status = "ABSENT"
                det_score = strict_score
                det_loc = None
                explanation = (
                    f"Missing or obscured at expected location (score={strict_score:.2f}, "
                    f"hole_penalty={strict_metrics['hole_penalty']:.2f}, flat_core={strict_metrics['flat_core_frac']:.2f})."
                )
        else:
            status = "REVIEW_REQUIRED"
            det_score = max(strict_score, shifted_score)
            det_loc = (
                {
                    "bbox": [bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy],
                    "centroid": [round(centroid[0] + dx, 1), round(centroid[1] + dy, 1)],
                    "displacement_px": [dx, dy],
                    "displacement_norm": round(disp_norm, 1),
                }
                if shifted_score > strict_score
                else None
            )
            explanation = (
                f"Ambiguous visual evidence (strict={strict_score:.2f}, shifted={shifted_score:.2f}); "
                "flagged REVIEW_REQUIRED."
            )

        results.append(
            ComponentDetectionResult(
                name=spec.name,
                unique_id=comp.unique_id,
                stencil_value=spec.stencil_value,
                node_id=spec.node_id,
                category=cat,
                is_visible=True,
                status=status,
                detection_score=round(float(det_score), 4),
                pixel_area=area,
                expected_location=expected_loc,
                detected_location=det_loc,
                bbox=bbox,
                centroid=centroid,
                displacement_px=(dx, dy),
                displacement_norm=round(disp_norm, 2),
                used_physical_reference=use_ref,
                metrics=strict_metrics,
                explanation=explanation,
            )
        )

    return InspectionResult(
        case_id=case_id,
        sample_name=sample_name,
        resolution=(w, h),
        registration=registration,
        components=results,
        warnings=warn_list,
        used_physical_reference=verified_reference is not None,
        reference_sample_name=verified_reference.reference_sample_name if verified_reference else None,
        dinov2_active=bool(dino_scorer and dino_scorer.available),
    )
