"""Stencil mask extraction, anti-aliasing artifact filtering, and CAD component cropping."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from src.config import InspectionConfig
from src.data_loader import ComponentSpec


VisibilityStatus = Literal["VISIBLE", "NOT_VISIBLE"]
ComponentCategory = Literal["structural", "washer", "fastener"]


def classify_component_category(
    name: str, pixel_area: int, image_area: int
) -> ComponentCategory:
    """Infer functional part category from component name and pixel footprint."""
    low = name.lower()
    if "washer" in low:
        return "washer"
    if any(k in low for k in ("nut", "bolt", "screw", "hex")):
        return "fastener"
    if any(k in low for k in ("box", "cover", "plate")) or pixel_area > 0.03 * image_area:
        return "structural"
    return "fastener"


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_")
    return slug or "component"


@dataclass
class MaskChannelInfo:
    """Detected channel and encoding metadata for a stencil mask image."""

    channel_index: int
    channel_name: str
    encoding: str
    background_value: int
    channel_nonzero_counts: dict[str, int]
    unique_values: list[int]


@dataclass
class ParsedComponentMask:
    """Cleaned mask geometry, contours, and visibility metadata for one component."""

    unique_id: str
    display_name: str
    spec: ComponentSpec
    is_visible: bool
    visibility_status: VisibilityStatus
    visibility_reason: str  # "visible" | "zero_pixels" | "anti_alias_edge_artifact"
    raw_pixel_count: int
    interior_pixel_count: int
    cleaned_pixel_count: int
    bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) inclusive-exclusive
    width_px: int
    height_px: int
    centroid: tuple[float, float] | None
    contours: list[np.ndarray] = field(default_factory=list)
    mask: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))


@dataclass
class ExtractedComponentCrop:
    """Cropped CAD component image (RGBA & RGB) and aligned binary mask crop."""

    unique_id: str
    name: str
    stencil_value: int
    bbox: tuple[int, int, int, int]
    rgba_crop: np.ndarray
    rgb_crop: np.ndarray
    binary_mask_crop: np.ndarray


@dataclass
class ParsedMaskBundle:
    """Complete parsed stencil map and component breakdown for a CAD frame."""

    stencil_map: np.ndarray  # Single-channel uint8 (H, W)
    cleaned_stencil_map: np.ndarray  # Noise-free component IDs for visible parts
    channel_info: MaskChannelInfo
    components: list[ParsedComponentMask]
    visible_components: list[ParsedComponentMask]
    non_visible_components: list[ParsedComponentMask]


def detect_stencil_channel(
    mask_rgb: np.ndarray, preferred_channel: int = 0
) -> MaskChannelInfo:
    """Inspect mask channels and identify which channel carries stencil IDs."""
    if mask_rgb.ndim == 2:
        vals = sorted(int(v) for v in np.unique(mask_rgb))
        return MaskChannelInfo(
            channel_index=0,
            channel_name="GRAY",
            encoding=f"{mask_rgb.dtype} single-channel integer StencilValue",
            background_value=0,
            channel_nonzero_counts={"GRAY": int(np.count_nonzero(mask_rgb))},
            unique_values=vals,
        )

    if mask_rgb.ndim != 3 or mask_rgb.shape[2] < 3:
        raise ValueError(f"Expected 3-channel mask image, got shape {mask_rgb.shape}.")

    names = ["R", "G", "B"]
    nz_counts = {
        names[i]: int(np.count_nonzero(mask_rgb[:, :, i])) for i in range(3)
    }

    # Prefer configured channel if it contains data; otherwise choose channel with most non-zero pixels
    if nz_counts[names[preferred_channel]] > 0:
        chosen = preferred_channel
    else:
        chosen = max(range(3), key=lambda i: nz_counts[names[i]])

    plane = mask_rgb[:, :, chosen]
    vals = sorted(int(v) for v in np.unique(plane))
    return MaskChannelInfo(
        channel_index=chosen,
        channel_name=names[chosen],
        encoding=f"{mask_rgb.dtype} integer StencilValue in {names[chosen]} channel (0=background)",
        background_value=0,
        channel_nonzero_counts=nz_counts,
        unique_values=vals,
    )


def extract_stencil_channel(
    mask_rgb: np.ndarray, channel_index: int = 0
) -> np.ndarray:
    """Extract the 1D stencil ID plane from an RGB mask array.

    In ``Mask_00_00.bmp``, the Red channel (RGB index 0; OpenCV BGR index 2)
    stores integer ``StencilValue`` IDs while Green and Blue channels are zero.
    """
    if mask_rgb.ndim == 2:
        return mask_rgb.astype(np.uint8, copy=False)
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] <= channel_index:
        raise ValueError(
            f"Expected mask with >= {channel_index + 1} channels, got shape {mask_rgb.shape}."
        )
    return mask_rgb[:, :, channel_index].astype(np.uint8, copy=False)


def resize_mask_nearest(
    mask: np.ndarray, target_wh: tuple[int, int]
) -> np.ndarray:
    """Resize a stencil map or binary mask using nearest-neighbor interpolation.

    Preserves exact integer ``StencilValue`` IDs (or boolean 0/1 mask values)
    without introducing interpolated phantom IDs.
    """
    tw, th = int(target_wh[0]), int(target_wh[1])
    if tw <= 0 or th <= 0:
        raise ValueError(f"Target dimensions must be positive, got {target_wh}.")
    was_bool = mask.dtype == bool
    src = mask.astype(np.uint8) if was_bool else mask
    resized = cv2.resize(src, (tw, th), interpolation=cv2.INTER_NEAREST)
    return (resized > 0) if was_bool else resized


def parse_component_masks(
    mask_rgb: np.ndarray,
    component_specs: list[ComponentSpec],
    config: InspectionConfig | None = None,
) -> ParsedMaskBundle:
    """Parse every component mask and separate true visible parts from edge artifacts.

    Generates an individual binary segmentation mask for **every** listed component
    (all-False for ``NOT_VISIBLE`` components), assigns deterministic unique IDs
    even when ``Name`` values repeat, and extracts contours, bounding boxes,
    width/height, centroids, and areas for visible components.
    """
    cfg = config or InspectionConfig()
    channel_info = detect_stencil_channel(
        mask_rgb, preferred_channel=cfg.mask_rgb_channel
    )
    stencil_map = extract_stencil_channel(
        mask_rgb, channel_index=channel_info.channel_index
    )
    h, w = stencil_map.shape
    image_area = h * w
    min_cc_area = max(16, int(round(cfg.min_cc_area_ratio * image_area)))
    kernel_3x3 = np.ones((3, 3), dtype=np.uint8)

    # Track repeated part names so every component receives a unique ID & display label
    name_totals: dict[str, int] = {}
    for spec in component_specs:
        name_totals[spec.name] = name_totals.get(spec.name, 0) + 1
    name_seen: dict[str, int] = {}

    cleaned_map = np.zeros((h, w), dtype=np.uint8)
    parsed: list[ParsedComponentMask] = []
    visible: list[ParsedComponentMask] = []
    non_visible: list[ParsedComponentMask] = []

    for spec in component_specs:
        sv = spec.stencil_value
        name_seen[spec.name] = name_seen.get(spec.name, 0) + 1
        occ = name_seen[spec.name]
        is_repeated_name = name_totals[spec.name] > 1

        unique_id = f"sv{sv:03d}_{_slugify(spec.name)}"
        if is_repeated_name:
            unique_id = f"{unique_id}_dup{occ}"
            display_name = f"{spec.name} [sv={sv} #{occ}]"
        else:
            display_name = spec.name

        binary_u8 = (stencil_map == sv).astype(np.uint8)
        raw_count = int(binary_u8.sum())
        empty_mask = np.zeros((h, w), dtype=bool)

        if raw_count == 0:
            item = ParsedComponentMask(
                unique_id=unique_id,
                display_name=display_name,
                spec=spec,
                is_visible=False,
                visibility_status="NOT_VISIBLE",
                visibility_reason="zero_pixels",
                raw_pixel_count=0,
                interior_pixel_count=0,
                cleaned_pixel_count=0,
                bbox=None,
                width_px=0,
                height_px=0,
                centroid=None,
                contours=[],
                mask=empty_mask,
            )
            parsed.append(item)
            non_visible.append(item)
            continue

        eroded = cv2.erode(binary_u8, kernel_3x3, iterations=1)
        interior_count = int(eroded.sum())

        if interior_count < cfg.min_interior_pixels:
            item = ParsedComponentMask(
                unique_id=unique_id,
                display_name=display_name,
                spec=spec,
                is_visible=False,
                visibility_status="NOT_VISIBLE",
                visibility_reason="anti_alias_edge_artifact",
                raw_pixel_count=raw_count,
                interior_pixel_count=interior_count,
                cleaned_pixel_count=0,
                bbox=None,
                width_px=0,
                height_px=0,
                centroid=None,
                contours=[],
                mask=empty_mask,
            )
            parsed.append(item)
            non_visible.append(item)
            continue

        # Remove stray 1-px interpolation specks attached to valid components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_u8, connectivity=8
        )
        clean_mask = np.zeros((h, w), dtype=bool)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = int(areas.max())
            keep_thresh = min(min_cc_area, max(16, int(0.15 * max_area)))
            for lbl_idx in range(1, num_labels):
                if stats[lbl_idx, cv2.CC_STAT_AREA] >= keep_thresh:
                    comp_eroded = cv2.erode(
                        (labels == lbl_idx).astype(np.uint8), kernel_3x3, iterations=1
                    )
                    if int(comp_eroded.sum()) > 0:
                        clean_mask |= labels == lbl_idx

        cleaned_count = int(clean_mask.sum())
        if cleaned_count == 0:
            item = ParsedComponentMask(
                unique_id=unique_id,
                display_name=display_name,
                spec=spec,
                is_visible=False,
                visibility_status="NOT_VISIBLE",
                visibility_reason="anti_alias_edge_artifact",
                raw_pixel_count=raw_count,
                interior_pixel_count=interior_count,
                cleaned_pixel_count=0,
                bbox=None,
                width_px=0,
                height_px=0,
                centroid=None,
                contours=[],
                mask=empty_mask,
            )
            parsed.append(item)
            non_visible.append(item)
            continue

        ys, xs = np.where(clean_mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        width_px = x2 - x1
        height_px = y2 - y1
        centroid = (float(xs.mean()), float(ys.mean()))

        contours_raw, _ = cv2.findContours(
            clean_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = [cnt.reshape(-1, 2) for cnt in contours_raw]

        cleaned_map[clean_mask] = sv

        item = ParsedComponentMask(
            unique_id=unique_id,
            display_name=display_name,
            spec=spec,
            is_visible=True,
            visibility_status="VISIBLE",
            visibility_reason="visible",
            raw_pixel_count=raw_count,
            interior_pixel_count=interior_count,
            cleaned_pixel_count=cleaned_count,
            bbox=(x1, y1, x2, y2),
            width_px=width_px,
            height_px=height_px,
            centroid=centroid,
            contours=contours,
            mask=clean_mask,
        )
        parsed.append(item)
        visible.append(item)

    return ParsedMaskBundle(
        stencil_map=stencil_map,
        cleaned_stencil_map=cleaned_map,
        channel_info=channel_info,
        components=parsed,
        visible_components=visible,
        non_visible_components=non_visible,
    )


def extract_cad_component_crops(
    cad_rgb: np.ndarray,
    mask_bundle: ParsedMaskBundle,
) -> dict[str, ExtractedComponentCrop]:
    """Extract individual cropped CAD RGBA/RGB images and masks for every visible part."""
    crops: dict[str, ExtractedComponentCrop] = {}
    for comp in mask_bundle.visible_components:
        if comp.bbox is None:
            continue
        x1, y1, x2, y2 = comp.bbox
        m_crop = comp.mask[y1:y2, x1:x2]
        rgb_patch = cad_rgb[y1:y2, x1:x2].copy()
        rgb_masked = np.zeros_like(rgb_patch)
        rgb_masked[m_crop] = rgb_patch[m_crop]

        rgba_crop = np.zeros((y2 - y1, x2 - x1, 4), dtype=np.uint8)
        rgba_crop[:, :, :3] = rgb_masked
        rgba_crop[:, :, 3] = (m_crop.astype(np.uint8)) * 255

        crops[comp.unique_id] = ExtractedComponentCrop(
            unique_id=comp.unique_id,
            name=comp.display_name,
            stencil_value=comp.spec.stencil_value,
            bbox=comp.bbox,
            rgba_crop=rgba_crop,
            rgb_crop=rgb_masked,
            binary_mask_crop=(m_crop.astype(np.uint8)) * 255,
        )
    return crops
