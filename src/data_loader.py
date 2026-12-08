"""Dataset discovery, validation, and safe image/JSON loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import InspectionConfig


class DatasetError(Exception):
    """Base exception for dataset discovery and validation errors."""


class MissingFileError(DatasetError):
    """Raised when a required dataset file or directory is missing."""


class CorruptImageError(DatasetError):
    """Raised when an image file cannot be decoded or has invalid shape/dtype."""


class InvalidMetadataError(DatasetError):
    """Raised when JSON metadata is malformed or violates the expected schema."""


class ResolutionMismatchError(DatasetError):
    """Raised when CAD, mask, and physical images do not share identical WxH."""


@dataclass(frozen=True)
class ComponentSpec:
    """Single component entry from 0000.json."""

    node_id: int
    name: str
    stencil_value: int


@dataclass
class TestCaseDescriptor:
    """Discovered test case folder and its associated file paths."""

    case_id: str
    case_dir: Path
    cad_path: Path
    mask_path: Path
    metadata_path: Path
    physical_paths: list[Path]


@dataclass
class LoadedInspectionSample:
    """Validated images and metadata for a single (CAD, Mask, Physical) inspection."""

    case_id: str
    sample_name: str
    physical_path: Path
    cad_path: Path
    mask_path: Path
    metadata_path: Path
    cad_rgb: np.ndarray
    physical_rgb: np.ndarray
    mask_rgb: np.ndarray
    components: list[ComponentSpec]
    json_mask_key: str
    warnings: list[str] = field(default_factory=list)

    @property
    def resolution(self) -> tuple[int, int]:
        """Return (width, height) of the validated images."""
        h, w = self.cad_rgb.shape[:2]
        return (w, h)


def _natural_bg_sort_key(path: Path) -> tuple[int, str]:
    """Ensure BG_00.png sorts before BG_00_TestImage*.png."""
    stem = path.stem.lower()
    if stem == "bg_00":
        return (0, stem)
    return (1, stem)


def discover_test_cases(
    dataset_dir: Path | str,
    config: InspectionConfig | None = None,
    strict: bool = True,
) -> list[TestCaseDescriptor]:
    """Recursively discover test cases inside ``dataset_dir``.

    A folder is treated as a test case if it contains any of the expected marker
    files (``0000.json``, ``FG_00.png``, ``Mask_00_00.bmp``, or ``BG_00*.png``).
    When ``strict=True``, incomplete test-case folders raise ``MissingFileError``.
    """
    cfg = config or InspectionConfig()
    root = Path(dataset_dir)
    if not root.exists():
        raise MissingFileError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise MissingFileError(f"Dataset path is not a directory: {root}")

    candidate_dirs = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    discovered: list[TestCaseDescriptor] = []

    for folder in candidate_dirs:
        cad_path = folder / cfg.cad_filename
        mask_path = folder / cfg.mask_filename
        meta_path = folder / cfg.metadata_filename
        bg_paths = sorted(folder.glob(cfg.physical_pattern), key=_natural_bg_sort_key)

        has_any_marker = (
            cad_path.exists() or mask_path.exists() or meta_path.exists() or bool(bg_paths)
        )
        if not has_any_marker:
            continue

        missing = []
        if not cad_path.is_file():
            missing.append(cfg.cad_filename)
        if not mask_path.is_file():
            missing.append(cfg.mask_filename)
        if not meta_path.is_file():
            missing.append(cfg.metadata_filename)
        if not bg_paths:
            missing.append(cfg.physical_pattern)

        if missing:
            msg = f"Incomplete test case in '{folder}': missing {', '.join(missing)}"
            if strict:
                raise MissingFileError(msg)
            continue

        case_id = "TestCase1" if folder == root else folder.relative_to(root).as_posix()
        discovered.append(
            TestCaseDescriptor(
                case_id=case_id,
                case_dir=folder,
                cad_path=cad_path,
                mask_path=mask_path,
                metadata_path=meta_path,
                physical_paths=bg_paths,
            )
        )

    if not discovered:
        raise MissingFileError(
            f"No valid test cases found inside '{root}'. "
            f"Expected {cfg.cad_filename}, {cfg.mask_filename}, {cfg.metadata_filename}, and {cfg.physical_pattern}."
        )
    return discovered


def load_rgb_image(path: Path | str) -> tuple[np.ndarray, list[str]]:
    """Load an image file safely as a 3-channel uint8 RGB array.

    Alpha channels (if present) are stripped cleanly after checking for partial
    transparency (which emits a non-fatal warning, e.g., edited halos).
    """
    img_path = Path(path)
    if not img_path.is_file():
        raise MissingFileError(f"Image file not found: {img_path}")

    warnings: list[str] = []
    try:
        with Image.open(img_path) as im:
            im.load()
            mode = im.mode
            arr = np.asarray(im)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptImageError(f"Failed to decode image '{img_path}': {exc}") from exc

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim != 3 or arr.shape[2] < 3:
        raise CorruptImageError(
            f"Image '{img_path}' has unsupported shape {arr.shape} (mode={mode})."
        )

    if arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        if np.any(alpha < 255):
            n_partial = int((alpha < 255).sum())
            warnings.append(
                f"{img_path.name}: {n_partial} pixels have alpha < 255; alpha channel stripped."
            )
        arr = arr[:, :, :3]
    elif arr.shape[2] > 4:
        arr = arr[:, :, :3]

    if arr.dtype == np.uint16:
        arr = np.clip(np.round(arr.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(arr.max()) <= 1.0 else 1.0
        arr = np.clip(np.round(arr * scale), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise CorruptImageError(f"Image '{img_path}' has zero width or height.")

    return np.ascontiguousarray(arr), warnings


def load_metadata(
    metadata_path: Path | str, expected_mask_filename: str = "Mask_00_00.bmp"
) -> tuple[str, list[ComponentSpec], list[str]]:
    """Parse ``0000.json`` safely, handling key mismatches across test cases."""
    path = Path(metadata_path)
    if not path.is_file():
        raise MissingFileError(f"Metadata JSON file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data: Any = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidMetadataError(f"Invalid JSON in '{path}': {exc}") from exc

    if not isinstance(data, dict) or not data:
        raise InvalidMetadataError(
            f"Metadata JSON '{path}' must be a non-empty JSON object."
        )

    warnings: list[str] = []
    if expected_mask_filename in data and isinstance(data[expected_mask_filename], list):
        chosen_key = expected_mask_filename
    else:
        list_keys = [k for k, v in data.items() if isinstance(v, list)]
        if not list_keys:
            raise InvalidMetadataError(
                f"Metadata JSON '{path}' does not contain a component list."
            )
        chosen_key = list_keys[0]
        if chosen_key != expected_mask_filename:
            warnings.append(
                f"{path.name}: top-level key '{chosen_key}' differs from mask filename "
                f"'{expected_mask_filename}'; using '{chosen_key}'."
            )

    raw_entries = data[chosen_key]
    components: list[ComponentSpec] = []
    seen_stencils: set[int] = set()

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            raise InvalidMetadataError(
                f"Metadata '{path}' entry #{idx} must be an object, got {type(entry).__name__}."
            )
        if "Name" not in entry or "StencilValue" not in entry:
            raise InvalidMetadataError(
                f"Metadata '{path}' entry #{idx} missing 'Name' or 'StencilValue'."
            )
        name = entry["Name"]
        sv = entry["StencilValue"]
        node_id = entry.get("NodeId", 0)

        if not isinstance(name, str) or not name.strip():
            raise InvalidMetadataError(
                f"Metadata '{path}' entry #{idx} has invalid 'Name': {name!r}."
            )
        if not isinstance(sv, int) or isinstance(sv, bool) or not (1 <= sv <= 255):
            raise InvalidMetadataError(
                f"Metadata '{path}' entry #{idx} has invalid 'StencilValue': {sv!r}."
            )
        if not isinstance(node_id, int) or isinstance(node_id, bool):
            raise InvalidMetadataError(
                f"Metadata '{path}' entry #{idx} has invalid 'NodeId': {node_id!r}."
            )
        if sv in seen_stencils:
            raise InvalidMetadataError(
                f"Metadata '{path}' contains duplicate StencilValue {sv}."
            )
        seen_stencils.add(sv)
        components.append(ComponentSpec(node_id=node_id, name=name, stencil_value=sv))

    if not components:
        raise InvalidMetadataError(f"Metadata '{path}' defines 0 components.")

    return chosen_key, components, warnings


def load_inspection_sample(
    descriptor: TestCaseDescriptor,
    physical_path: Path | str,
    config: InspectionConfig | None = None,
) -> LoadedInspectionSample:
    """Load and validate CAD, mask, metadata, and one physical test image."""
    cfg = config or InspectionConfig()
    phys_path = Path(physical_path)

    cad_rgb, cad_warn = load_rgb_image(descriptor.cad_path)
    mask_rgb, mask_warn = load_rgb_image(descriptor.mask_path)
    phys_rgb, phys_warn = load_rgb_image(phys_path)

    if cad_rgb.shape[:2] != mask_rgb.shape[:2]:
        raise ResolutionMismatchError(
            f"CAD image {descriptor.cad_path.name} shape {cad_rgb.shape[:2]} != "
            f"mask {descriptor.mask_path.name} shape {mask_rgb.shape[:2]}."
        )
    if cad_rgb.shape[:2] != phys_rgb.shape[:2]:
        raise ResolutionMismatchError(
            f"Physical image {phys_path.name} shape {phys_rgb.shape[:2]} != "
            f"CAD {descriptor.cad_path.name} shape {cad_rgb.shape[:2]}."
        )

    json_key, components, meta_warn = load_metadata(
        descriptor.metadata_path, expected_mask_filename=descriptor.mask_path.name
    )

    all_warnings = cad_warn + mask_warn + phys_warn + meta_warn
    return LoadedInspectionSample(
        case_id=descriptor.case_id,
        sample_name=phys_path.stem,
        physical_path=phys_path,
        cad_path=descriptor.cad_path,
        mask_path=descriptor.mask_path,
        metadata_path=descriptor.metadata_path,
        cad_rgb=cad_rgb,
        physical_rgb=phys_rgb,
        mask_rgb=mask_rgb,
        components=components,
        json_mask_key=json_key,
        warnings=all_warnings,
    )


def load_all_samples(
    dataset_dir: Path | str, config: InspectionConfig | None = None
) -> list[LoadedInspectionSample]:
    """Convenience helper to discover and load every physical sample across all test cases."""
    cfg = config or InspectionConfig()
    descriptors = discover_test_cases(dataset_dir, config=cfg, strict=True)
    samples: list[LoadedInspectionSample] = []
    for desc in descriptors:
        for phys_path in desc.physical_paths:
            samples.append(load_inspection_sample(desc, phys_path, config=cfg))
    return samples

