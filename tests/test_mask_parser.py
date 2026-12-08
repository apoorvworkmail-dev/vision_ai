"""Tests for Red-channel stencil parsing, anti-aliasing filtering, and CAD extraction."""

from __future__ import annotations

import numpy as np

from src.config import DEFAULT_PROJECT_ROOT, InspectionConfig
from src.data_loader import ComponentSpec, discover_test_cases, load_inspection_sample
from src.mask_parser import (
    detect_stencil_channel,
    extract_cad_component_crops,
    extract_stencil_channel,
    parse_component_masks,
    resize_mask_nearest,
)


DATASET_DIR = DEFAULT_PROJECT_ROOT / "dataset"


def test_extract_stencil_channel_uses_red_only() -> None:
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[2:6, 2:6, 0] = 17  # Red channel
    rgb[:, :, 1] = 99
    rgb[:, :, 2] = 55
    plane = extract_stencil_channel(rgb, channel_index=0)
    assert plane.shape == (10, 10)
    assert int(plane[3, 3]) == 17
    assert int(plane[0, 0]) == 0


def test_detect_stencil_channel_and_nearest_resize() -> None:
    mask_rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    mask_rgb[5:15, 5:15, 0] = 5
    mask_rgb[20:35, 20:35, 0] = 32

    ch = detect_stencil_channel(mask_rgb, preferred_channel=0)
    assert ch.channel_name == "R"
    assert ch.channel_index == 0
    assert ch.unique_values == [0, 5, 32]

    resized = resize_mask_nearest(mask_rgb[:, :, 0], (23, 19))
    assert resized.shape == (19, 23)
    # Nearest-neighbor resizing must never invent interpolated values like 16 or 18
    assert set(np.unique(resized).tolist()).issubset({0, 5, 32})


def test_anti_aliased_1px_artifact_filtered_out() -> None:
    mask_rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    mask_rgb[4:16, 4:16, 0] = 16
    mask_rgb[5:15, 5:15, 0] = 32
    specs = [
        ComponentSpec(0, "GhostEdgePart", 16),
        ComponentSpec(0, "Box", 32),
        ComponentSpec(0, "OccludedPart", 9),
    ]
    bundle = parse_component_masks(mask_rgb, specs)
    by_name = {c.spec.name: c for c in bundle.components}

    assert by_name["Box"].is_visible is True
    assert by_name["Box"].visibility_status == "VISIBLE"
    assert by_name["Box"].width_px == 10
    assert by_name["Box"].height_px == 10
    assert len(by_name["Box"].contours) == 1
    assert by_name["Box"].mask.shape == (20, 20)

    assert by_name["GhostEdgePart"].is_visible is False
    assert by_name["GhostEdgePart"].visibility_status == "NOT_VISIBLE"
    assert by_name["GhostEdgePart"].visibility_reason == "anti_alias_edge_artifact"
    assert by_name["GhostEdgePart"].mask.shape == (20, 20)
    assert int(by_name["GhostEdgePart"].mask.sum()) == 0

    assert by_name["OccludedPart"].is_visible is False
    assert by_name["OccludedPart"].visibility_status == "NOT_VISIBLE"
    assert by_name["OccludedPart"].visibility_reason == "zero_pixels"
    assert int(by_name["OccludedPart"].mask.sum()) == 0


def test_repeated_component_names_get_unique_ids_and_crops() -> None:
    mask_rgb = np.zeros((30, 30, 3), dtype=np.uint8)
    mask_rgb[3:10, 3:10, 0] = 4
    mask_rgb[15:24, 15:24, 0] = 7
    cad_rgb = np.full((30, 30, 3), 120, dtype=np.uint8)

    specs = [
        ComponentSpec(0, "Bolt", 4),
        ComponentSpec(0, "Bolt", 7),
    ]
    bundle = parse_component_masks(mask_rgb, specs)
    assert len(bundle.visible_components) == 2
    uids = [c.unique_id for c in bundle.components]
    assert len(set(uids)) == 2
    assert uids[0] != uids[1]

    crops = extract_cad_component_crops(cad_rgb, bundle)
    assert set(crops.keys()) == set(uids)
    assert crops[uids[0]].rgba_crop.shape == (7, 7, 4)
    assert crops[uids[1]].rgba_crop.shape == (9, 9, 4)


def test_real_masks_visible_component_counts_and_individual_masks() -> None:
    cfg = InspectionConfig(dataset_dir=DATASET_DIR)
    descs = {d.case_id: d for d in discover_test_cases(DATASET_DIR, config=cfg)}

    tc1 = load_inspection_sample(descs["TestCase1"], descs["TestCase1"].physical_paths[0], cfg)
    b1 = parse_component_masks(tc1.mask_rgb, tc1.components, cfg)
    assert len(b1.components) == 32
    assert len(b1.visible_components) == 14
    assert len(b1.non_visible_components) == 18
    assert all(c.mask.shape == (3024, 4032) for c in b1.components)
    assert all(c.visibility_status == "NOT_VISIBLE" for c in b1.non_visible_components)
    assert all(len(c.contours) >= 1 and c.width_px > 0 and c.height_px > 0 for c in b1.visible_components)

    tc2 = load_inspection_sample(descs["TestCase2"], descs["TestCase2"].physical_paths[0], cfg)
    b2 = parse_component_masks(tc2.mask_rgb, tc2.components, cfg)
    assert len(b2.components) == 32
    assert len(b2.visible_components) == 8
    assert len(b2.non_visible_components) == 24
    assert all(c.mask.shape == (2176, 2902) for c in b2.components)
    assert all(c.visibility_status == "NOT_VISIBLE" for c in b2.non_visible_components)
