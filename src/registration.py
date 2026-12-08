"""CAD-to-physical registration benchmarking, geometric plausibility gates, and local search."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.config import InspectionConfig
from src.preprocessing import PreprocessedPair


@dataclass
class CandidateTransformReport:
    """Evaluation metrics and geometric plausibility check for one registration method."""

    method: str
    warp_matrix: np.ndarray  # 2x3 affine matrix mapping CAD -> Physical coords
    phys_to_cad_matrix: np.ndarray  # 2x3 inverse matrix mapping Physical -> CAD coords
    plausible: bool
    rejection_reason: str
    scale_x: float
    scale_y: float
    rotation_deg: float
    shear: float
    corner_shift_px: float
    grad_ncc: float
    edge_recall: float
    edge_precision: float
    edge_f1: float
    chamfer_dist_px: float
    inliers: int
    total_matches: int
    runtime_ms: float


@dataclass
class RegistrationResult:
    """Selected CAD-to-physical alignment, diagnostics, and benchmark table."""

    warp_matrix: np.ndarray  # 2x3 affine matrix mapping CAD -> Physical coords
    phys_to_cad_matrix: np.ndarray  # 2x3 inverse matrix mapping Physical -> CAD coords
    ecc_before: float
    ecc_after: float
    corner_shift_px: float
    applied: bool
    selected_method: str
    quality_status: str  # "GOOD" | "LOW_QUALITY_REVIEW"
    needs_manual_review: bool
    note: str
    final_metrics: CandidateTransformReport | None = None
    candidates: list[CandidateTransformReport] = field(default_factory=list)


def _normalize_for_ecc(arr: np.ndarray) -> np.ndarray:
    norm = arr.astype(np.float32)
    p99 = float(np.percentile(norm, 99.5))
    if p99 > 1e-6:
        norm = np.clip(norm / p99, 0.0, 1.0)
    return norm


def _compute_corner_shift(warp_2x3: np.ndarray, width: int, height: int) -> float:
    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [width - 1.0, 0.0, 1.0],
            [0.0, height - 1.0, 1.0],
            [width - 1.0, height - 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    warped = (warp_2x3 @ corners.T).T
    dists = np.linalg.norm(warped - corners[:, :2], axis=1)
    return float(dists.max())


def decompose_affine(warp_2x3: np.ndarray) -> tuple[float, float, float, float, float]:
    """Decompose a 2x3 affine matrix into (scale_x, scale_y, rotation_deg, shear, det)."""
    a = warp_2x3[:2, :2].astype(np.float64)
    det = float(np.linalg.det(a))
    # QR decomposition: A = Q * R where Q is rotation and R gives scales & shear
    q, r = np.linalg.qr(a)
    # Ensure positive diagonal on R by adjusting signs cleanly
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    r = (r.T * signs).T

    sx = float(r[0, 0])
    sy = float(r[1, 1])
    shear = float(r[0, 1] / (abs(sx) + 1e-9))
    rot_deg = float(np.degrees(np.arctan2(q[1, 0], q[0, 0])))
    return sx, sy, rot_deg, shear, det


def validate_affine_plausibility(
    warp_2x3: np.ndarray,
    width: int,
    height: int,
    cfg: InspectionConfig,
) -> tuple[bool, str, float, float, float, float, float]:
    """Reject geometrically implausible stretches, flips, shears, or huge shifts."""
    if warp_2x3 is None or warp_2x3.shape != (2, 3) or not np.all(np.isfinite(warp_2x3)):
        return False, "Non-finite or invalid matrix shape", 0.0, 0.0, 0.0, 0.0, 0.0

    sx, sy, rot_deg, shear, det = decompose_affine(warp_2x3)
    corner_shift = _compute_corner_shift(warp_2x3, width, height)
    diag = float(np.hypot(width, height))
    max_shift = cfg.max_registration_shift_ratio * diag

    reasons: list[str] = []
    if det <= 0.0:
        reasons.append(f"non-positive determinant ({det:.3f})")
    if not (1.0 - cfg.max_scale_deviation <= sx <= 1.0 + cfg.max_scale_deviation):
        reasons.append(f"scale_x={sx:.3f} outside [{1-cfg.max_scale_deviation:.2f}, {1+cfg.max_scale_deviation:.2f}]")
    if not (1.0 - cfg.max_scale_deviation <= sy <= 1.0 + cfg.max_scale_deviation):
        reasons.append(f"scale_y={sy:.3f} outside [{1-cfg.max_scale_deviation:.2f}, {1+cfg.max_scale_deviation:.2f}]")
    if abs(rot_deg) > cfg.max_rotation_deg:
        reasons.append(f"rotation={rot_deg:.2f}deg > {cfg.max_rotation_deg:.1f}deg")
    if abs(shear) > cfg.max_shear:
        reasons.append(f"shear={shear:.3f} > {cfg.max_shear:.3f}")
    if corner_shift > max_shift:
        reasons.append(f"corner_shift={corner_shift:.1f}px > {max_shift:.1f}px")

    if reasons:
        return False, "; ".join(reasons), sx, sy, rot_deg, shear, corner_shift
    return True, "OK", sx, sy, rot_deg, shear, corner_shift


def _safe_invert_affine(warp_cad_to_phys: np.ndarray) -> np.ndarray:
    try:
        inv = cv2.invertAffineTransform(warp_cad_to_phys.astype(np.float32))
        if np.all(np.isfinite(inv)):
            return inv.astype(np.float32)
    except cv2.error:
        pass
    return np.eye(2, 3, dtype=np.float32)


def _evaluate_candidate_metrics(
    method: str,
    warp_full: np.ndarray,
    cad_g_small: np.ndarray,
    phys_g_small: np.ndarray,
    cad_edge_small: np.ndarray,
    phys_edge_small: np.ndarray,
    roi_small: np.ndarray,
    scale: float,
    full_w: int,
    full_h: int,
    cfg: InspectionConfig,
    inliers: int = 0,
    total_matches: int = 0,
    runtime_ms: float = 0.0,
    pre_rejection: str = "",
) -> CandidateTransformReport:
    """Score any candidate 2x3 CAD->Physical transform on stable structural geometry."""
    plausible, reason, sx, sy, rot_deg, shear, corner_shift = validate_affine_plausibility(
        warp_full, full_w, full_h, cfg
    )
    if pre_rejection:
        plausible = False
        reason = pre_rejection if reason == "OK" else f"{pre_rejection}; {reason}"

    phys_to_cad_full = _safe_invert_affine(warp_full)

    # Downscaled Physical -> CAD warp for fast quality evaluation
    p2c_small = phys_to_cad_full.copy()
    p2c_small[0, 2] *= scale
    p2c_small[1, 2] *= scale

    sh, sw = cad_g_small.shape
    aligned_phys_g = cv2.warpAffine(
        phys_g_small, p2c_small, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    aligned_phys_edge = cv2.warpAffine(
        phys_edge_small, p2c_small, (sw, sh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    valid = roi_small > 0
    if np.any(valid) and float(np.std(aligned_phys_g[valid])) > 1e-6 and float(np.std(cad_g_small[valid])) > 1e-6:
        grad_ncc = float(np.corrcoef(cad_g_small[valid].ravel(), aligned_phys_g[valid].ravel())[0, 1])
        if np.isnan(grad_ncc):
            grad_ncc = 0.0
    else:
        grad_ncc = 0.0

    # Structural edge recall, precision, F1, and Chamfer distance within tolerance
    cad_e = (cad_edge_small > 0) & valid
    phys_e = (aligned_phys_edge > 0) & valid

    diag_small = float(np.hypot(sw, sh))
    tol_r = max(3, int(round(0.004 * diag_small)))
    tol_k = np.ones((2 * tol_r + 1, 2 * tol_r + 1), np.uint8)

    if np.any(cad_e) and np.any(phys_e):
        phys_tol = cv2.dilate(phys_e.astype(np.uint8), tol_k) > 0
        cad_tol = cv2.dilate(cad_e.astype(np.uint8), tol_k) > 0
        recall = float((cad_e & phys_tol).sum()) / float(cad_e.sum())
        precision = float((phys_e & cad_tol).sum()) / float(phys_e.sum())
        f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 1e-9 else 0.0

        dt_phys = cv2.distanceTransform((~phys_e).astype(np.uint8), cv2.DIST_L2, 3)
        chamfer_px = float(np.mean(dt_phys[cad_e])) / scale
    else:
        recall, precision, f1, chamfer_px = 0.0, 0.0, 0.0, float("inf")

    return CandidateTransformReport(
        method=method,
        warp_matrix=warp_full.astype(np.float32),
        phys_to_cad_matrix=phys_to_cad_full.astype(np.float32),
        plausible=plausible,
        rejection_reason=reason,
        scale_x=round(sx, 4),
        scale_y=round(sy, 4),
        rotation_deg=round(rot_deg, 3),
        shear=round(shear, 4),
        corner_shift_px=round(corner_shift, 2),
        grad_ncc=round(grad_ncc, 4),
        edge_recall=round(recall, 4),
        edge_precision=round(precision, 4),
        edge_f1=round(f1, 4),
        chamfer_dist_px=round(chamfer_px, 2) if np.isfinite(chamfer_px) else 9999.0,
        inliers=inliers,
        total_matches=total_matches,
        runtime_ms=round(runtime_ms, 1),
    )


def _run_keypoint_ransac(
    method: str,
    cad_u8: np.ndarray,
    phys_u8: np.ndarray,
    roi_u8: np.ndarray,
    scale: float,
) -> tuple[np.ndarray | None, int, int, str]:
    """Run SIFT or ORB feature matching + RANSAC affine estimation inside structural ROI."""
    if method == "sift_ransac":
        detector = cv2.SIFT_create(nfeatures=2000)
        norm_type = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=2500)
        norm_type = cv2.NORM_HAMMING

    kp1, des1 = detector.detectAndCompute(cad_u8, roi_u8)
    kp2, des2 = detector.detectAndCompute(phys_u8, roi_u8)

    if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
        return None, 0, 0, f"Insufficient keypoints ({len(kp1)} CAD, {len(kp2)} physical)"

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < 6:
        return None, 0, len(good), f"Too few ratio-test matches ({len(good)} < 6)"

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    warp_small, inlier_mask = cv2.estimateAffine2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=2000, confidence=0.99
    )
    if warp_small is None or inlier_mask is None:
        return None, 0, len(good), "RANSAC failed to estimate affine model"

    inliers = int(inlier_mask.sum())
    if inliers < 6:
        return None, inliers, len(good), f"Too few RANSAC inliers ({inliers} < 6)"

    warp_full = warp_small.astype(np.float32).copy()
    warp_full[0, 2] /= scale
    warp_full[1, 2] /= scale
    return warp_full, inliers, len(good), ""


def _run_ecc_on_fields(
    tmpl_field: np.ndarray,
    input_field: np.ndarray,
    roi_u8: np.ndarray,
    scale: float,
    max_iters: int,
    eps: float,
) -> tuple[np.ndarray | None, str]:
    """Run ECC affine optimization on normalized gradient or edge-proximity fields."""
    warp_small = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, eps)
    try:
        _, warp_small = cv2.findTransformECC(
            templateImage=tmpl_field,
            inputImage=input_field,
            warpMatrix=warp_small,
            motionType=cv2.MOTION_AFFINE,
            criteria=criteria,
            inputMask=roi_u8,
            gaussFiltSize=5,
        )
    except cv2.error as exc:
        return None, f"ECC failed to converge ({exc})"

    warp_full = warp_small.astype(np.float32).copy()
    warp_full[0, 2] /= scale
    warp_full[1, 2] /= scale
    return warp_full, ""


def align_cad_to_physical(
    prep: PreprocessedPair,
    config: InspectionConfig | None = None,
) -> RegistrationResult:
    """Benchmark registration methods on stable assembly structures and pick safe alignment."""
    cfg = config or InspectionConfig()
    h, w = prep.cad_gray.shape
    identity = np.eye(2, 3, dtype=np.float32)

    scale = cfg.registration_scale
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))

    cad_g_small = _normalize_for_ecc(
        cv2.GaussianBlur(
            cv2.resize(prep.cad_grad_mag, (sw, sh), interpolation=cv2.INTER_AREA), (7, 7), 1.5
        )
    )
    phys_g_small = _normalize_for_ecc(
        cv2.GaussianBlur(
            cv2.resize(prep.physical_grad_mag, (sw, sh), interpolation=cv2.INTER_AREA), (7, 7), 1.5
        )
    )

    roi_small = cv2.resize(
        prep.structural_roi_mask.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST
    )
    cad_denoised_small = cv2.resize(prep.cad_denoised, (sw, sh), interpolation=cv2.INTER_AREA)
    phys_denoised_small = cv2.resize(prep.physical_denoised, (sw, sh), interpolation=cv2.INTER_AREA)

    # Compute structural Canny edges at registration scale cleanly
    cad_edge_small = cv2.Canny(cad_denoised_small, 35, 100)
    phys_edge_small = cv2.Canny(phys_denoised_small, 35, 100)

    # 1. Pre-aligned (identity) baseline
    t0 = time.perf_counter()
    baseline = _evaluate_candidate_metrics(
        "pre_aligned",
        identity,
        cad_g_small,
        phys_g_small,
        cad_edge_small,
        phys_edge_small,
        roi_small,
        scale,
        w,
        h,
        cfg,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )

    if not cfg.enable_registration or cfg.registration_mode == "pre_aligned":
        needs_review = (
            baseline.grad_ncc < cfg.min_grad_ncc_good
            or baseline.edge_f1 < cfg.min_edge_f1_good
        )
        q_status = "LOW_QUALITY_REVIEW" if needs_review else "GOOD"
        return RegistrationResult(
            warp_matrix=identity,
            phys_to_cad_matrix=identity,
            ecc_before=baseline.grad_ncc,
            ecc_after=baseline.grad_ncc,
            corner_shift_px=0.0,
            applied=False,
            selected_method="pre_aligned",
            quality_status=q_status,
            needs_manual_review=needs_review,
            note=f"Pre-aligned mode selected (grad_ncc={baseline.grad_ncc:.3f}, edge_f1={baseline.edge_f1:.3f}, status={q_status}).",
            final_metrics=baseline,
            candidates=[baseline],
        )

    candidates: list[CandidateTransformReport] = [baseline]

    # 2. SIFT + RANSAC
    t0 = time.perf_counter()
    sift_m, sift_in, sift_tot, sift_err = _run_keypoint_ransac(
        "sift_ransac", cad_denoised_small, phys_denoised_small, roi_small, scale
    )
    candidates.append(
        _evaluate_candidate_metrics(
            "sift_ransac",
            sift_m if sift_m is not None else identity,
            cad_g_small,
            phys_g_small,
            cad_edge_small,
            phys_edge_small,
            roi_small,
            scale,
            w,
            h,
            cfg,
            inliers=sift_in,
            total_matches=sift_tot,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            pre_rejection=sift_err,
        )
    )

    # 3. ORB + RANSAC
    t0 = time.perf_counter()
    orb_m, orb_in, orb_tot, orb_err = _run_keypoint_ransac(
        "orb_ransac", cad_denoised_small, phys_denoised_small, roi_small, scale
    )
    candidates.append(
        _evaluate_candidate_metrics(
            "orb_ransac",
            orb_m if orb_m is not None else identity,
            cad_g_small,
            phys_g_small,
            cad_edge_small,
            phys_edge_small,
            roi_small,
            scale,
            w,
            h,
            cfg,
            inliers=orb_in,
            total_matches=orb_tot,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            pre_rejection=orb_err,
        )
    )

    # 4. ECC on structural gradient magnitude
    t0 = time.perf_counter()
    ecc_m, ecc_err = _run_ecc_on_fields(
        cad_g_small, phys_g_small, roi_small, scale, cfg.ecc_max_iterations, cfg.ecc_eps
    )
    candidates.append(
        _evaluate_candidate_metrics(
            "ecc",
            ecc_m if ecc_m is not None else identity,
            cad_g_small,
            phys_g_small,
            cad_edge_small,
            phys_edge_small,
            roi_small,
            scale,
            w,
            h,
            cfg,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            pre_rejection=ecc_err,
        )
    )

    # 5. Edge-based alignment (exponential distance-transform proximity field)
    t0 = time.perf_counter()
    cad_e_valid = (cad_edge_small > 0) & (roi_small > 0)
    phys_e_valid = (phys_edge_small > 0) & (roi_small > 0)
    if np.any(cad_e_valid) and np.any(phys_e_valid):
        dt_c = cv2.distanceTransform((~cad_e_valid).astype(np.uint8), cv2.DIST_L2, 3)
        dt_p = cv2.distanceTransform((~phys_e_valid).astype(np.uint8), cv2.DIST_L2, 3)
        cad_prox = np.exp(-dt_c / 4.5).astype(np.float32)
        phys_prox = np.exp(-dt_p / 4.5).astype(np.float32)
        edge_m, edge_err = _run_ecc_on_fields(
            cad_prox, phys_prox, roi_small, scale, cfg.ecc_max_iterations, cfg.ecc_eps
        )
    else:
        edge_m, edge_err = None, "No structural Canny edges in ROI"

    candidates.append(
        _evaluate_candidate_metrics(
            "edge_based",
            edge_m if edge_m is not None else identity,
            cad_g_small,
            phys_g_small,
            cad_edge_small,
            phys_edge_small,
            roi_small,
            scale,
            w,
            h,
            cfg,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            pre_rejection=edge_err,
        )
    )

    # Select best candidate honoring requested mode & strict plausibility/gain gates
    chosen = baseline
    if cfg.registration_mode != "auto":
        req = next((c for c in candidates if c.method == cfg.registration_mode), None)
        if req is not None and req.plausible and req.method != "pre_aligned":
            chosen = req
    else:
        improving = [
            c
            for c in candidates
            if c.method != "pre_aligned"
            and c.plausible
            and (c.grad_ncc >= baseline.grad_ncc + cfg.min_ecc_improvement)
            and (c.edge_f1 >= baseline.edge_f1 - 0.02)
            and (c.chamfer_dist_px <= baseline.chamfer_dist_px + 2.0)
        ]
        if improving:
            chosen = max(improving, key=lambda c: (c.edge_f1 + 0.5 * c.grad_ncc))

    applied = chosen.method != "pre_aligned"
    needs_review = (
        chosen.grad_ncc < cfg.min_grad_ncc_good
        or chosen.edge_f1 < cfg.min_edge_f1_good
    )
    q_status = "LOW_QUALITY_REVIEW" if needs_review else "GOOD"
    note = (
        f"Selected '{chosen.method}' (applied={applied}, grad_ncc={baseline.grad_ncc:.3f}->{chosen.grad_ncc:.3f}, "
        f"edge_f1={baseline.edge_f1:.3f}->{chosen.edge_f1:.3f}, chamfer={chosen.chamfer_dist_px:.1f}px, "
        f"shift={chosen.corner_shift_px:.1f}px, quality={q_status})."
    )

    return RegistrationResult(
        warp_matrix=chosen.warp_matrix,
        phys_to_cad_matrix=chosen.phys_to_cad_matrix,
        ecc_before=baseline.grad_ncc,
        ecc_after=chosen.grad_ncc,
        corner_shift_px=chosen.corner_shift_px,
        applied=applied,
        selected_method=chosen.method,
        quality_status=q_status,
        needs_manual_review=needs_review,
        note=note,
        final_metrics=chosen,
        candidates=candidates,
    )


def warp_physical_to_cad(
    physical_rgb: np.ndarray,
    registration: RegistrationResult,
) -> np.ndarray:
    """Warp the physical image into the CAD coordinate frame (or copy if pre-aligned)."""
    if not registration.applied:
        return physical_rgb.copy()
    h, w = physical_rgb.shape[:2]
    return cv2.warpAffine(
        physical_rgb,
        registration.phys_to_cad_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def warp_binary_mask(mask: np.ndarray, warp_matrix: np.ndarray) -> np.ndarray:
    """Warp a boolean component mask into the physical frame using nearest-neighbor."""
    h, w = mask.shape
    warped = cv2.warpAffine(
        mask.astype(np.uint8),
        warp_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 0


def warp_stencil_map(stencil_map: np.ndarray, warp_matrix: np.ndarray) -> np.ndarray:
    """Warp an integer stencil ID map into the physical frame using nearest-neighbor."""
    h, w = stencil_map.shape
    return cv2.warpAffine(
        stencil_map,
        warp_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
