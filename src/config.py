"""Configuration dataclasses and default thresholds for the inspection pipeline."""

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class InspectionConfig:
    """Configurable paths, mask parsing rules, registration params, and thresholds."""

    # Paths
    dataset_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "dataset")
    output_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "results")

    # Expected dataset filenames
    cad_filename: str = "FG_00.png"
    mask_filename: str = "Mask_00_00.bmp"
    metadata_filename: str = "0000.json"
    physical_pattern: str = "BG_00*.png"

    # Mask channel & artifact filtering
    # Red channel holds StencilValue IDs (RGB index 0, OpenCV BGR index 2)
    mask_rgb_channel: int = 0
    min_interior_pixels: int = 1
    min_cc_area_ratio: float = 2.0e-5  # Drops stray 1-5 px edge speckles

    # Preprocessing & resolution normalization
    working_max_dim: int | None = None  # Optional max(W, H) resize target (None = native)
    clahe_clip_limit: float = 2.5
    clahe_tile_grid: tuple[int, int] = (8, 8)
    denoise_method: str = "gaussian"  # "gaussian" | "bilateral"
    lighting_norm_sigma: float = 45.0
    canny_sigma: float = 0.33

    # CAD-to-physical registration & quality gates
    enable_registration: bool = True
    registration_mode: str = "auto"  # "auto" | "pre_aligned" | "ecc" | "edge_based" | "sift_ransac" | "orb_ransac"
    registration_scale: float = 0.25
    ecc_max_iterations: int = 100
    ecc_eps: float = 1e-5
    max_registration_shift_ratio: float = 0.04  # Max corner shift as fraction of diagonal
    max_scale_deviation: float = 0.08
    max_rotation_deg: float = 8.0
    max_shear: float = 0.05
    min_ecc_improvement: float = 0.02
    min_edge_f1_good: float = 0.45
    min_grad_ncc_good: float = 0.22

    # Component presence & displacement thresholds (heuristic multi-cue scores in [0, 1])
    present_score_threshold: float = 0.56
    absent_score_threshold: float = 0.42
    max_displacement_ratio: float = 0.015  # Relative to image diagonal (~75 px on 4K)
    displacement_review_ratio: float = 0.005  # Flag REVIEW_REQUIRED if displaced beyond ~25 px
    min_visible_area_ratio: float = 1.5e-4  # Very tiny edge parts -> boundary review bias

    # Verified physical reference & optional pretrained embedding settings
    use_verified_reference: bool = True
    reference_verify_threshold: float = 0.62
    use_dinov2: bool = False  # Optional pretrained DINOv2 cosine cue (requires torch)

    # Fastener local search radius as fraction of component equivalent radius
    local_search_radius_factor: float = 0.55
    local_search_max_px: int = 90

    # Visualization colors in RGB
    color_present_rgb: tuple[int, int, int] = (34, 197, 94)     # Green
    color_absent_rgb: tuple[int, int, int] = (239, 68, 68)      # Red
    color_uncertain_rgb: tuple[int, int, int] = (245, 158, 11)  # Amber
    color_non_visible_rgb: tuple[int, int, int] = (148, 163, 184)
    overlay_alpha: float = 0.38

    def __post_init__(self) -> None:
        self.dataset_dir = Path(self.dataset_dir)
        self.output_dir = Path(self.output_dir)
        if not 0 <= self.mask_rgb_channel <= 2:
            raise ValueError("mask_rgb_channel must be 0 (R), 1 (G), or 2 (B).")
        if self.absent_score_threshold > self.present_score_threshold:
            raise ValueError(
                "absent_score_threshold cannot exceed present_score_threshold."
            )

