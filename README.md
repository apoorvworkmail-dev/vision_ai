# VisionInspect AI — Intelligent CAD Assembly Verification

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-green.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-28%20Verified-10B981.svg)](#testing--evaluation-results)

**VisionInspect AI** is a zero-training computer vision system and metrology architecture for verifying mechanical assemblies against CAD reference renders, discrete segmentation masks, and engineering component manifests.

![VisionInspect AI Synthetic Demo Output](docs/assets/demo_inspection_preview.png)
*Live pipeline output on the included procedural synthetic assembly (`demo_dataset/`): present hardware highlighted in **green**, absent countersunk bolt highlighted in **red** at its expected location despite hole-rim edges, and hidden/anti-aliasing artifacts cleanly quarantined as **`NOT_VISIBLE`**.*

---

## 1. Project Overview

In industrial manufacturing and final assembly QA, human operators and camera rigs must confirm that every expected bolt, nut, washer, cover, and bracket is actually installed before downstream machining or shipment.

Naive pixel-difference checks fail immediately in real factory settings because CAD renders have flat synthetic shading (and arbitrary false-color coding), while physical photographs exhibit directional shadows, metallic specular reflections, slight camera shifts, and heavy background clutter. **VisionInspect AI** solves this CAD-to-real domain gap by combining discrete Red-channel stencil parsing, structural-ROI image registration behind QR affine plausibility checks, and a 7-cue hybrid computer vision presence engine with explicit circular empty-hole rejection and human-in-the-loop review states.

---

## 2. Problem Statement

### Problem Statement 1 — 2D Component Presence & Completeness Verification *(Implemented)*
Given a CAD reference render (`FG_00.png`), a per-pixel stencil segmentation map (`Mask_00_00.bmp`), a JSON component manifest (`0000.json`), and one or more physical assembly images (`BG_00*.png`):
- Identify every component listed in the JSON manifest (`32` parts in production cases; `8` parts in `demo_dataset/`).
- Separate truly visible components from occluded or 1-px anti-aliased boundary artifacts (`NOT_VISIBLE`).
- Classify each visible part as **`PRESENT`**, **`ABSENT`**, or **`REVIEW_REQUIRED`**.
- Render clear side-by-side overlays marking **present components in green** and **missing components in red** at their exact expected datum locations.

### Problem Statement 2 — 3D Location, Orientation & Dimensional Metrology *(High-Level Architecture)*
Define a physically grounded end-to-end architecture to verify whether physical components satisfy millimeter-level position $(X, Y, Z)$, angular orientation/tilt, physical dimensions $(L, W, H, D, A_{\text{mm}^2})$, and geometric tolerances against a 3D CAD model.

---

## 3. Key Features

- **Resilient Dataset & Metadata Validation (`src/data_loader.py`):** Recursive case discovery, automatic fallback for mismatched JSON top-level keys, `uint16`/float image normalization, partial alpha-halo warnings, and strict `W×H` resolution enforcement.
- **Anti-Aliasing Stencil Parser (`src/mask_parser.py`):** Automatic stencil-channel detection (Red plane `RGB[0]` / BGR `2`), nearest-neighbor interpolation invariants (`cv2.INTER_NEAREST`), `$3\times 3$` morphological interior erosion to quarantine hidden seam bleed as `NOT_VISIBLE`, and deterministic `unique_id` generation for duplicate part names.
- **Domain-Resilient Preprocessing (`src/preprocessing.py`):** Aspect-preserving resolution scaling, Retinex-style CIE $L^*a^*b^*$ illumination normalization (`0.65` equalized + `0.35` raw blend), CLAHE, Gaussian/bilateral denoising, Scharr derivatives, median-guided adaptive Canny edges, and L2-Hys HOG descriptors.
- **Structural-ROI Registration (`src/registration.py`):** Excludes small fasteners from the alignment mask (`structural_roi_mask`) so missing bolts never pull global registration. Benchmarks `pre_aligned`, `sift_ransac`, `orb_ransac`, normalized gradient-`ecc`, and exponential distance-transform `edge_based` transforms behind **QR-decomposition affine plausibility gates** (`scale`, `rotation`, `shear`, `det`, `corner_shift`).
- **Hybrid Multi-Cue Presence & Empty-Hole Detector (`src/part_detector.py`):** Combines 7 complementary CAD-to-real cues plus optional Verified Physical Reference (`BG_00.png`) and optional DINOv2 (`torch`) similarity, bounded gradient `TM_CCOEFF_NORMED` local shift search, and core-based empty bolt-hole / dark-occlusion penalties.
- **Interactive Industrial Dashboard (`app.py`):** Dark-themed Streamlit workstation featuring KPI cards, an automated assembly verdict banner, **4-Panel Grid**, **Interactive Wipe Slider (CAD ↔ Physical)**, **Hi-Res 5-Panel Zoom Loupe** with focus reticle, status/category table filters, PNG/CSV/JSON/Markdown downloads, plus dedicated **System Architecture (PS2)** and **About Project** tabs.

---

## 4. Technology Stack

| Layer | Technologies (`requirements.txt`) | Rationale |
|---|---|---|
| **Core Vision & Numerics** | Python `3.11+`, `numpy==2.4.6`, `opencv-python==5.1.0.95`, `scikit-image==0.26.0`, `pillow==13.0.0` | Deterministic C-speed morphology, Scharr gradients, Canny, RANSAC, ECC, distance transforms, HOG, SSIM, and strict image decoding on CPU without heavyweight training dependencies. |
| **Data & Analytics** | `pandas==3.1.2`, `matplotlib==3.11.2` | Structured component tables, JSON/CSV serialization, and score-vs-threshold charts. |
| **Interactive UI** | `streamlit==1.68.0` | In-process caching (`@st.cache_resource` / `@st.cache_data`) for instant zoom/wipe/toggle interaction over 4K imagery. |
| **Quality Assurance** | `pytest==9.2.0` | Unit, mask, registration, end-to-end pipeline, reporting, and headless Streamlit `AppTest` verification. |
| **Optional Deep Embeddings** | `torch>=2.1.0` *(optional `--use-dinov2`)* | Optional pretrained ViT-S/14 cosine similarity cue, gracefully skipped when `torch` is not installed. |

---

## 5. System Architecture (PS1 + PS2)

![VisionInspect AI End-to-End Architecture](docs/architecture_diagram.svg)

Full technical specifications, projection mathematics ($\lambda \tilde{\mathbf{u}} = K[R \mid \mathbf{t}]\mathbf{X}$), four calibrated millimeter recovery pathways (CAD ray-plane intersection, fiducial scale, RGB-D, stereo), worked millimeter tolerance calculations, and YAML GD&T rules are documented in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** and **[docs/ARCHITECTURE.pdf](docs/ARCHITECTURE.pdf)**.

---

## 6. Detection Methodology

```text
  Inputs (FG_00.png, Mask_00_00.bmp, 0000.json, BG_00*.png)
         │
         ▼
  [1] Mask Parser ──► Extract Red Stencil IDs ─► 3x3 Erosion ─► NOT_VISIBLE vs. VISIBLE
         │
         ▼
  [2] Preprocessing ─► Lab-L Retinex ─► CLAHE ─► Gaussian ─► Scharr + Adaptive Canny + Structural ROI
         │
         ▼
  [3] Registration ──► Benchmark Identity / SIFT / ORB / Grad-ECC / Edge-ECC ─► QR Plausibility Gates
         │
         ▼
  [4] Hybrid Detector
      ├── Structural Parts (box / cover): 0.55 Boundary Edge Recall + 0.20 Surface Coherence + 0.15 Grad Orient + 0.10 SSIM
      └── Fasteners / Washers: Bounded TM_CCOEFF_NORMED Search + 7 CAD-Real Cues (+ Optional Ref / DINOv2)
             └─► Eroded-Core Dark-Occlusion (-0.35) & Empty-Hole (-0.30) Penalty ─► PRESENT / ABSENT / REVIEW_REQUIRED
```

### Why Classic Single-Cue Metrics Fail Alone
- **Flat-to-Shiny Domain Gap:** Empty dark recessed holes look more similar to smooth flat CAD renders under raw SSIM than textured zinc metallic bolts (**inverted single-cue SSIM separation**).
- **Circular Hole-Rim Illusion:** Removing a bolt leaves a sharp circular hole edge matching bolt outer edge recall (`0.67–0.74`) and Hu contour shape (`0.83–0.86`). Inspecting the **eroded interior core** luminance gradient and specular reflections relative to each image's host plate baseline separates solid bolts from empty holes.

---

## 7. Project Structure

```text
VisionInspect-AI/
├── src/
│   ├── __init__.py
│   ├── config.py               # Relative paths, hyperparameters, heuristic thresholds & palette
│   ├── data_loader.py          # Case discovery, schema/resolution checks, safe uint8 RGB decoding
│   ├── mask_parser.py          # Stencil channel detection, 3x3 artifact filtering, crops
│   ├── preprocessing.py        # Retinex Lab-L norm, CLAHE, Scharr, adaptive Canny, HOG, structural ROI
│   ├── registration.py         # Candidate registration benchmark & QR affine plausibility validator
│   ├── part_detector.py        # Structural & 7-cue fastener detector, empty-hole checks, physical ref
│   ├── visualizer.py           # Side-by-side overlays, wipe slider, 5-panel hi-res zoom loupe
│   └── report_generator.py     # JSON, CSV, extraction & registration diagnostic reports
├── demo_dataset/               # Original synthetic public demonstration assembly (no company data)
├── docs/
│   ├── ARCHITECTURE.md         # Problem Statement 2 10-stage 3D CAD metrology specification
│   ├── ARCHITECTURE.pdf        # Formatted architectural reference
│   ├── architecture_diagram.svg# End-to-end PS1/PS2 vector architecture diagram
│   └── assets/                 # Public synthetic demo showcase imagery
├── scripts/
│   └── evaluate_qa.py          # Decoupled QA benchmark, single-cue ablation & stress perturbations
├── tests/                      # 28 unit, registration, mask, pipeline, report & UI AppTest checks
├── results/.gitkeep            # Local runtime output placeholder (generated files gitignored)
├── app.py                      # Streamlit interactive inspection dashboard
├── main.py                     # CLI batch pipeline runner
├── setup.bat                   # One-step Windows virtual environment installer
├── run.bat                     # Windows launcher (UI / --cli / --test / --qa)
├── pytest.ini                  # Pytest root & test path settings
├── requirements.txt            # Pinned direct dependencies
└── .gitignore                  # Excludes private datasets, company reports, venv & caches
```

*(Note: Confidential company-provided datasets, derived company-data screenshots, local virtual environments, and credential artifacts are excluded via `.gitignore`.)*

---

## 8. Installation Instructions

### Prerequisites
- Python **3.11+** (tested on Python `3.11.5`)

### Windows One-Step Setup
```powershell
git clone <your-private-repo-url> VisionInspect-AI
cd VisionInspect-AI
.\setup.bat
```

### Cross-Platform Virtual Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional DINOv2 cue: install `torch` separately if `--use-dinov2` is desired; default CPU inference runs purely on NumPy/OpenCV/scikit-image.)*

---

## 9. Execution Commands

### A. Run Public Synthetic Demonstration (`demo_dataset/`)
Anyone cloning this repository can run the full pipeline immediately without external datasets:
```powershell
.\.venv\Scripts\python.exe main.py --dataset demo_dataset --output demo_results
```
Or launch the UI and use **Full Custom CAD + Physical** mode in the sidebar to upload `demo_dataset/FG_00.png`, `demo_dataset/Mask_00_00.bmp`, `demo_dataset/0000.json`, and `demo_dataset/BG_00_TestImage.png`.

### B. Launch the Interactive Streamlit Dashboard
```powershell
.\run.bat
# Or directly:
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```
Open **`http://localhost:8501`** in your browser.

### C. CLI Options (`main.py`)
```powershell
.\.venv\Scripts\python.exe main.py --dataset demo_dataset --output demo_results
.\.venv\Scripts\python.exe main.py --dataset <path_to_dataset> --case TestCase1 --no-ref
.\.venv\Scripts\python.exe main.py --dataset <path_to_dataset> --present-thresh 0.56 --absent-thresh 0.42 --reg-mode auto
.\.venv\Scripts\python.exe main.py --dataset <path_to_dataset> --extract-only
.\.venv\Scripts\python.exe main.py --dataset <path_to_dataset> --register-only
```

### D. Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 10. Testing & Evaluation Results

All results below reflect actual executed outputs without synthetic inflation:

- **Automated Test Suite (`pytest -v`):** **`28 passed in 136.37s`** across `tests/test_app.py`, `tests/test_data_loader.py`, `tests/test_mask_parser.py`, `tests/test_pipeline.py`, `tests/test_registration.py`, and `tests/test_report_generator.py` *(requires the private local `dataset/` folder for full dataset integration & AppTest checks; `test_mask_parser` synthetic speckle tests and `test_data_loader`/`test_registration` synthetic unit checks validate core primitives directly).*
- **Synthetic Public Demo Benchmark (`demo_dataset/`):**
  - `BG_00.png` (all present, subtle `(+8, -5) px` translation): **`PRESENT=6, ABSENT=0, REVIEW_REQUIRED=0, NOT_VISIBLE=2 | Reg=ecc (GOOD)`**.
  - `BG_00_TestImage.png` (top-right countersunk bolt missing as dark circular recess, `(-7, +6) px` translation): **`PRESENT=5, ABSENT=1, REVIEW_REQUIRED=0, NOT_VISIBLE=2 | Reg=ecc (GOOD)`**.
- **Held-Out & Full Benchmark Summary (`5` multi-resolution inspection images, `160` total listed instances, thresholds `present=0.56 / absent=0.42`):**
  - **Reliably Labeled Visible Accuracy (`58` instances):** **`1.0000`** (`58/58`; Missing Precision = `1.00`, Missing Recall = `1.00`, Macro F1 = `1.0000`).
  - **Occluded Part Safety:** **`0 / 96`** non-visible parts falsely flagged as `ABSENT`.
  - **Single-Cue vs. Full-Hybrid Ablation (`52` visible fasteners/washers):** Naive single-cue SSIM showed inverted separation (`-0.0895`); combining all 7 cues + empty-hole/background evidence yielded a **`+0.5643` mean separation gap** (`100.00%` binary separability at `0.50`).
  - **Perturbation Robustness Summary:** Maintained `1.0000` missing precision under `+30` / `-30` brightness shifts, `(+15, -12) px` translation, `1.5°` rotation, and moderate $\sigma=12$ Gaussian noise (`0` false `ABSENT`/`PRESENT` errors; ambiguous frames routed safely to `REVIEW_REQUIRED`).

---

## 11. Limitations

1. **Limited Benchmark Sample Size:** Five images of a single physical box assembly (`58` non-ambiguous visible labels, `5` missing instances) do not establish tight statistical generalization across arbitrary assemblies or factories.
2. **Silhouette-Border Clutter Sensitivity:** Components sitting directly on the outer silhouette boundary remain sensitive to textured backgrounds under ~1 px alignment drift (1 `UNCERTAIN` border fastener scored `0.6628` `PRESENT` on a test variant rather than `REVIEW_REQUIRED`).
3. **Severe Sensor Noise ($\sigma \ge 24$):** Heavy synthetic Gaussian noise ($\sigma=24$) overwhelms small fastener textures and drops strict accuracy to `38.24%`.
4. **Specular Highlight Assumption for Metal Fasteners:** Matte/dark-anodized bolts that match painted plate reflectance without metallic highlights can resemble empty recessed holes.
5. **2D Monocular Scope:** Single-camera uncalibrated RGB imagery cannot measure true physical dimensions (mm) or out-of-plane depth ($Z$); full metrology requires the calibrated PS2 architecture in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 12. Future Improvements

- **Instance Segmentation on Physical Frames:** Fine-tune Mask R-CNN / Mask2Former / SAM 2 on domain-randomized CAD renders so physical contours are segmented independently of expected CAD masks.
- **Calibrated 6-DoF Metrology (PS2):** Integrate Zhang camera intrinsics (`cv2.calibrateCamera`), RGB-D/stereo depth, $SE(3)$ PnP + Edge-ICP pose refinement, and Hungarian bipartite matching for millimeter tolerances.
- **Multi-View Inspection Cell:** Fuse 4–6 calibrated camera angles on an inspection rig to inspect occluded back/interior components currently hidden in single views.
- **Calibrated Confidence Modeling:** Train logistic/isotonic score calibration on larger multi-assembly datasets so output scores represent true posterior probabilities rather than heuristic similarity scores.
