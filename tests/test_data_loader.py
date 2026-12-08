"""Tests for dataset discovery, metadata parsing, and validation error handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import DEFAULT_PROJECT_ROOT, InspectionConfig
from src.data_loader import (
    CorruptImageError,
    InvalidMetadataError,
    MissingFileError,
    ResolutionMismatchError,
    discover_test_cases,
    load_all_samples,
    load_inspection_sample,
)


DATASET_DIR = DEFAULT_PROJECT_ROOT / "dataset"


def _write_dummy_case(
    folder: Path,
    wh: tuple[int, int] = (64, 48),
    phys_wh: tuple[int, int] | None = None,
    json_key: str = "Mask_00_00.bmp",
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    w, h = wh
    pw, ph = phys_wh or wh
    Image.fromarray(np.zeros((h, w, 4), dtype=np.uint8)).save(folder / "FG_00.png")
    Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(folder / "Mask_00_00.bmp")
    Image.fromarray(np.zeros((ph, pw, 4), dtype=np.uint8)).save(folder / "BG_00.png")
    meta = {json_key: [{"NodeId": 0, "Name": "Box", "StencilValue": 1}]}
    (folder / "0000.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def test_discover_real_dataset_test_cases() -> None:
    cfg = InspectionConfig(dataset_dir=DATASET_DIR)
    cases = discover_test_cases(DATASET_DIR, config=cfg, strict=True)
    case_map = {c.case_id: c for c in cases}

    assert set(case_map.keys()) == {"TestCase1", "TestCase2"}
    tc1_names = [p.name for p in case_map["TestCase1"].physical_paths]
    assert tc1_names == [
        "BG_00.png",
        "BG_00_TestImage.png",
        "BG_00_TestImage2.png",
        "BG_00_TestImage3.png",
    ]
    tc2_names = [p.name for p in case_map["TestCase2"].physical_paths]
    assert tc2_names == ["BG_00.png"]


def test_load_all_real_samples_and_resolutions() -> None:
    cfg = InspectionConfig(dataset_dir=DATASET_DIR)
    samples = load_all_samples(DATASET_DIR, config=cfg)
    assert len(samples) == 5

    tc1_samples = [s for s in samples if s.case_id == "TestCase1"]
    tc2_samples = [s for s in samples if s.case_id == "TestCase2"]
    assert all(s.resolution == (4032, 3024) for s in tc1_samples)
    assert all(s.resolution == (2902, 2176) for s in tc2_samples)
    assert all(s.cad_rgb.shape[2] == 3 and s.physical_rgb.shape[2] == 3 for s in samples)
    assert tc2_samples[0].json_mask_key == "0000_00.bmp"
    assert any("differs from mask filename" in w for w in tc2_samples[0].warnings)


def test_missing_dataset_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(MissingFileError):
        discover_test_cases(tmp_path / "does_not_exist")


def test_incomplete_case_raises_missing_file(tmp_path: Path) -> None:
    case_dir = _write_dummy_case(tmp_path / "incomplete")
    (case_dir / "FG_00.png").unlink()
    with pytest.raises(MissingFileError, match="FG_00.png"):
        discover_test_cases(tmp_path, strict=True)


def test_corrupt_image_raises(tmp_path: Path) -> None:
    case_dir = _write_dummy_case(tmp_path)
    (case_dir / "BG_00.png").write_bytes(b"not a valid png")
    descs = discover_test_cases(tmp_path)
    with pytest.raises(CorruptImageError):
        load_inspection_sample(descs[0], descs[0].physical_paths[0])


def test_invalid_json_and_duplicate_stencil_raise(tmp_path: Path) -> None:
    case_dir = _write_dummy_case(tmp_path)
    (case_dir / "0000.json").write_text("{broken json", encoding="utf-8")
    descs = discover_test_cases(tmp_path)
    with pytest.raises(InvalidMetadataError):
        load_inspection_sample(descs[0], descs[0].physical_paths[0])

    # Duplicate StencilValue
    dup_meta = {
        "Mask_00_00.bmp": [
            {"NodeId": 0, "Name": "A", "StencilValue": 5},
            {"NodeId": 0, "Name": "B", "StencilValue": 5},
        ]
    }
    (case_dir / "0000.json").write_text(json.dumps(dup_meta), encoding="utf-8")
    with pytest.raises(InvalidMetadataError, match="duplicate StencilValue"):
        load_inspection_sample(descs[0], descs[0].physical_paths[0])


def test_resolution_mismatch_raises(tmp_path: Path) -> None:
    _write_dummy_case(tmp_path, wh=(64, 48), phys_wh=(100, 80))
    descs = discover_test_cases(tmp_path)
    with pytest.raises(ResolutionMismatchError):
        load_inspection_sample(descs[0], descs[0].physical_paths[0])


def test_uint16_image_scaled_cleanly(tmp_path: Path) -> None:
    from src.data_loader import load_rgb_image

    arr16 = np.full((32, 32), 32768, dtype=np.uint16)
    p = tmp_path / "img16.png"
    Image.fromarray(arr16).save(p)
    rgb, _ = load_rgb_image(p)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (32, 32, 3)
    assert 125 <= int(rgb[0, 0, 0]) <= 130

