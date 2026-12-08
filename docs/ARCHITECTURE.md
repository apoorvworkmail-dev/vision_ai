# VisionInspect AI — High-Level Architecture for CAD Metrology (Problem Statement 2)

> **Scope & Status Boundary:** This document specifies the **proposed high-level architecture for Problem Statement 2** (verifying physical component **location**, **orientation**, **dimensions**, and **geometry** against a 3D CAD model in millimetres). Throughout this document, **Implemented (PS1)** components already built and verified in `src/` are explicitly distinguished from **Proposed Roadmap (PS2)** extensions.

![VisionInspect AI System Architecture](architecture_diagram.svg)

---

## 1. Problem Statement & System Boundary

### 1.1 Problem Statement 2 Objective
Given physical inspection capture(s) of a manufactured mechanical assembly and its reference 3D CAD assembly model, determine whether every visible component is:
1. **Present** (covered by PS1),
2. **Located and oriented correctly** ($X, Y, Z$ position, centroid displacement, angular tilt/spin, and relative spacing to neighbouring components), and
3. **Dimensionally and geometrically accurate** (length, width, height where measurable, diameter, projected/surface area, and contour/mesh deviation) within configurable engineering GD&T tolerances, yielding a deterministic **`PASS`**, **`FAIL`**, or **`REVIEW`** verdict.

### 1.2 Implemented System (PS1) vs. Proposed System (PS2)

| Pipeline Stage | Currently Implemented in `src/` (PS1) | Proposed Extension for Metrology (PS2) |
|---|---|---|
| **Inputs** | Uncalibrated RGB photos (`BG_00*.png`), CAD render (`FG_00.png`), stencil mask (`Mask_00_00.bmp`), `0000.json` | Calibrated RGB / RGB-D / Stereo captures + camera intrinsics $K$, distortion coeffs + 3D CAD STEP/glTF B-Rep mesh |
| **Calibration & Preprocessing** | Resolution normalization, Lab-L lighting norm, CLAHE, Gaussian/bilateral denoising, Scharr gradients, adaptive Canny (`src/preprocessing.py`) | Zhang's checkerboard camera calibration, Brown-Conrady lens undistortion (`cv2.undistort`), depth-map temporal filtering |
| **Registration & Pose** | 2D structural-ROI ECC & distance-transform edge affine alignment + QR plausibility gates (`src/registration.py`) | 6-DoF pose estimation $T_{\text{cam} \leftarrow \text{CAD}} \in SE(3)$ via PnP/FoundationPose + differentiable edge-ICP refinement |
| **Segmentation & Association** | Red-channel CAD stencil parsing, $3\times 3$ anti-aliasing artifact removal, contour extraction (`src/mask_parser.py`) | Instance segmentation on real frames (Mask R-CNN / fine-tuned SAM 2) + Hungarian bipartite matching to projected CAD parts |
| **Presence Verification** | 9-cue hybrid score + local template search + empty-hole/background check + verified physical ref (`src/part_detector.py`) | Integrated as Gate 1 of final decision engine (`ABSENT` $\rightarrow$ immediate `FAIL`) |
| **Location & Orientation** | Bounded 2D pixel shift $(\Delta x, \Delta y)$ for `REVIEW_REQUIRED` flagging | 3D/planar centroid $(\Delta X, \Delta Y, \Delta Z)$ in mm, surface normal tilt $\Delta\theta_{\text{tilt}}$, symmetry-aware spin $\Delta\phi$, neighbour graph errors |
| **Dimensions & Geometry** | Pixel area and axis-aligned bounding box $(W_{\text{px}}, H_{\text{px}})$ | Calibrated metric $L, W, H, D, A_{\text{mm}^2}$, rotated OBB/ellipse fits, Chamfer/Hausdorff & point-to-mesh deviation |
| **Decision Engine** | Component-level `PRESENT` / `ABSENT` / `REVIEW_REQUIRED` / `NOT_VISIBLE` | GD&T tolerance rules + measurement uncertainty guardbanding $\rightarrow$ Assembly **`PASS` / `FAIL` / `REVIEW`** |

---

## 2. Pixel-Level vs. Physical Millimetre Measurements

A foundational principle of optical metrology is that **pixel measurements cannot be equated to physical dimensions without metric scale recovery**:

- **Pixel-level measurements** ($\Delta x_{\text{px}}, W_{\text{px}}, A_{\text{px}}$) vary inversely with working distance $Z$, proportionally with focal length $f_{\text{px}}$, and non-linearly with radial lens distortion ($k_1, k_2$) and out-of-plane surface tilt $\cos\alpha$:
  $$\text{GSD}(Z) = \frac{Z}{f_{\text{px}}} \quad \left[\frac{\text{mm}}{\text{px}}\right]$$
- **Fundamental Monocular Limitation:** From a **single uncalibrated monocular RGB image**, **absolute 3D dimensions and out-of-plane $Z$ coordinates CANNOT be recovered reliably**. Because perspective projection $\lambda \tilde{\mathbf{u}} = K [R \mid \mathbf{t}] \mathbf{X}$ is invariant to simultaneous scaling of $\mathbf{t}$ and $\mathbf{X}$ by any factor $s > 0$, a $200\text{ mm}$ box at $Z = 500\text{ mm}$ projects identically to a $400\text{ mm}$ box at $Z = 1000\text{ mm}$.

### Four Sanctioned Pathways to Reliable Physical Measurements (mm)
1. **Calibrated Camera + Known CAD Planar Datum (Ray-Plane Intersection):** Using known intrinsics $K$ and estimated 6-DoF assembly pose $T_{\text{cam}\leftarrow\text{CAD}}$, each physical pixel ray $\mathbf{r} = K^{-1}\tilde{\mathbf{u}}$ intersects the known CAD face plane $\mathbf{n}^T \mathbf{X} + d = 0$, recovering exact metric $(X, Y, Z)$ for planar-mounted fasteners and plates (accurate for in-plane dimensions; cannot measure independent out-of-plane protrusion height $H$ without parallax).
2. **Known Reference Scale / Fiducial Artifact:** Placing a certified checkerboard/AprilTag target in the fixture plane—or anchoring scale on a verified rigid CAD structural dimension (e.g., machined plate width $W_{\text{CAD}}$ with certified fabrication tolerance)—resolves global scale $s$.
3. **Active Depth Camera (RGB-D / Structured Light / Time-of-Flight):** Directly provides per-pixel depth $Z(u, v)$, enabling true 3D point clouds $\mathbf{X} = Z(u,v) K^{-1}\tilde{\mathbf{u}}$ for height $H$, Z-offset $\Delta Z$, and 3D point-to-mesh signed distance (subject to depth sensor noise $\sigma_Z$ on shiny zinc fasteners).
4. **Calibrated Stereo Rig or Multi-View Triangulation:** Triangulates corresponding points across baseline $B$ via $Z = \frac{f_{\text{px}} B}{d_{\text{disparity}}}$, recovering full 3D geometry without active IR multipath interference on bare steel.

---

## 3. Detailed 10-Stage System Architecture

### Stage 1 — Camera Calibration & Lens Distortion Correction *(PS2 Extension over PS1 Preprocessing)*
- **Offline Intrinsic Calibration:** Capture $15\text{–}25$ views of a planar checkerboard using Zhang's method (`cv2.calibrateCamera`) to obtain intrinsic matrix $K$ and distortion vector $\mathbf{d} = [k_1, k_2, p_1, p_2, k_3]$:
  $$K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$
- **Radial & Tangential Undistortion:** Map raw sensor coordinates $(x_d, y_d)$ to ideal normalized coordinates via Brown-Conrady correction (`cv2.undistort` / `cv2.initUndistortRectifyMap`):
  $$x_{\text{corr}} = x\left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + 2p_1 x y + p_2(r^2 + 2x^2), \quad r^2 = x^2 + y^2$$
- **Existing PS1 Preprocessing:** After undistortion, execute the verified PS1 pipeline (`normalize_resolution_pair`, Lab-L Retinex lighting normalization, CLAHE, Gaussian/bilateral denoising, Scharr gradients, adaptive Canny edges).

### Stage 2 — Camera Pose Estimation *(PS2 Proposed)*
- **Coarse 6-DoF Pose Initialization:** Estimate $T_{\text{cam}\leftarrow\text{CAD}} = [R \mid \mathbf{t}] \in SE(3)$ using either:
  - **2D–3D Keypoint PnP + RANSAC** (`cv2.solvePnPRansac`) anchored on stable structural corners/slots (box corners, slot endpoints, cover corners—never small fasteners that may be absent), or
  - **Render-and-Compare / FoundationPose** initialized from CAD coarse bounding volume and refined iteratively against edges and depth.
- **Pose Verification:** Reject poses with high reprojection RMSE ($> 3.0\text{ px}$ after undistortion) or implausible camera distance/tilt, flagging `REVIEW` if unreliable.

### Stage 3 — CAD-to-Real Image Registration & Coordinate Mapping *(PS1 2D Affine + PS2 SE(3) Projection)*
- **PS1 Implemented:** Gradient-ECC and exponential distance-transform edge alignment masked strictly to `structural_roi_mask`, validated by QR affine decomposition (`scale`, `rotation`, `shear`, `corner_shift`).
- **PS2 Projection & Refinement:** Project the 3D CAD assembly into the undistorted camera frame via $P = K[R \mid \mathbf{t}]$, refine $SE(3)$ pose via **Edge-ICP** minimizing projected CAD B-Rep edge distance to physical Canny edges, and generate a **pixel-exact projected CAD component mask** $M_{\text{CAD}}^{(i)}$ and nominal 3D plane/mesh equation per component $i$.

### Stage 4 — Instance Segmentation *(PS1 Mask Parser + PS2 Real-Frame AI Segmentation)*
- **CAD Reference Side (Implemented in PS1):** Parse Red-channel stencil masks with $3\times 3$ erosion artifact filtering to eliminate 1-px interpolated phantom IDs (`NOT_VISIBLE` vs. `VISIBLE`).
- **Physical Image Side (Proposed for PS2):** Run a fine-tuned instance segmentation network (**Mask R-CNN** with Swin/ConvNeXt backbone, **Mask2Former**, or **SAM 2** prompted by projected CAD bounding boxes) trained on domain-randomized synthetic CAD renders + real assembly photos to extract crisp physical instance masks $\{\hat{M}_j\}$ for every nut, bolt, washer, cover, and plate.
- **Why AI Segmentation is Required:** PS1 evaluates local evidence inside the *expected* CAD mask window; to measure a displaced bolt's true contour, diameter, and rotation independently of the CAD mask, physical pixels must be segmented directly on the real image.

### Stage 5 — Component Identification & Association *(PS2 Proposed)*
- **Challenge:** Mechanical assemblies contain repeated identical parts (e.g., `M8_nuts_1..6`, `Bolts_M8_1..4`, `large_washer_1..5`).
- **Hungarian Bipartite Assignment:** Construct an $N_{\text{vis}} \times M_{\text{det}}$ cost matrix between projected visible CAD components $i$ and detected physical instances $j$:
  $$C_{ij} = \alpha \left(1 - \text{IoU}(M_{\text{CAD}}^{(i)}, \hat{M}_j)\right) + \beta \frac{\|\mathbf{c}_{\text{CAD}}^{(i)} - \mathbf{c}_{\text{det}}^{(j)}\|_2}{d_{\text{search}}} + \gamma \, \mathbb{I}[\text{class}(i) \neq \text{class}(j)]$$
  Solve minimum-cost assignment (`scipy.optimize.linear_sum_assignment`) subject to gating threshold $C_{ij} \le C_{\max}$. Unmatched CAD components enter **Presence Check** (PS1 9-cue detector to confirm `ABSENT` vs. occluded `REVIEW`).

### Stage 6 — Component Centroid Extraction *(PS1 2D + PS2 Sub-Pixel & 3D)*
- **2D Sub-Pixel Centroid:** From physical mask $\hat{M}_j$ via raw image moments:
  $$(u_c, v_c) = \left(\frac{m_{10}}{m_{00}}, \frac{m_{01}}{m_{00}}\right), \quad m_{pq} = \sum_{(u,v) \in \hat{M}_j} u^p v^q$$
- **3D Metric Centroid (mm):**
  - *With RGB-D / Stereo:* Compute trimmed median over valid interior depth points $\mathbf{X}_k = Z_k K^{-1} \tilde{\mathbf{u}}_k$ to reject edge flying pixels.
  - *With Calibrated Monocular + CAD Face Plane:* Intersect camera ray $\lambda K^{-1} (u_c, v_c, 1)^T$ with the host structural CAD plane $\mathbf{n}_0^T \mathbf{X} + d_0 = 0$:
    $$\lambda = \frac{-d_0}{\mathbf{n}_0^T (K^{-1}\tilde{\mathbf{u}}_c)}, \qquad \mathbf{C}_{\text{phys}} = \lambda K^{-1}\tilde{\mathbf{u}}_c \in \mathbb{R}^3$$

### Stage 7 — Position & Orientation Verification *(PS2 Proposed)*
For each associated component $i$:
1. **3D Position & Centroid Displacement:**
   $$\Delta \mathbf{p}_i = \mathbf{C}_{\text{phys}}^{(i)} - \mathbf{C}_{\text{CAD}}^{(i)} = (\Delta X_i, \Delta Y_i, \Delta Z_i)^T, \qquad e_{\text{pos}, i} = \|\Delta \mathbf{p}_i\|_2 \text{ [mm]}$$
2. **Component Orientation & Angular Deviation:**
   - Estimate physical principal axes via 2D/3D PCA on segmented pixels/points (or RANSAC plane fit for plates/covers to obtain surface normal $\hat{\mathbf{n}}_{\text{phys}}$).
   - **Out-of-plane tilt error:** $\Delta\theta_{\text{tilt}} = \arccos\!\left(\operatorname{clip}(\hat{\mathbf{n}}_{\text{phys}} \cdot \hat{\mathbf{n}}_{\text{CAD}}, -1, 1)\right)$.
   - **Full 3D geodesic error:** $\Delta\theta_{SO(3)} = \arccos\!\left(\frac{\operatorname{tr}(R_{\text{phys}}^T R_{\text{CAD}}) - 1}{2}\right)$.
   - **Symmetry-aware fastener spin (hex heads/nuts):** A regular hexagonal bolt head has $6$-fold rotational symmetry ($60^\circ$), and circular washers have $SO(2)$ axial symmetry. Spin error is evaluated modulo symmetry order $k$:
     $$\Delta\phi_{\text{sym}} = \min_{m \in \mathbb{Z}} \left|\Delta\phi - m \cdot \frac{360^\circ}{k}\right| \quad (k=6 \text{ for hex bolts/nuts})$$
     *Important:* Hex bolt installation spin is normally unconstrained in assembly drawings unless torque-stripe alignment is specified; tilt $\Delta\theta_{\text{tilt}}$ (detecting cross-threading or loose bolts) is the primary angular check.
3. **Relative Position with Neighbouring Parts:**
   Construct an adjacency graph $E$ linking each part $i$ to its $K_{\text{nn}}$ nearest structural/fastener neighbours on the same sub-assembly. Compare pairwise vector distances:
   $$e_{\text{rel}, ij} = \left| \|\mathbf{C}_{\text{phys}}^{(i)} - \mathbf{C}_{\text{phys}}^{(j)}\|_2 - \|\mathbf{C}_{\text{CAD}}^{(i)} - \mathbf{C}_{\text{CAD}}^{(j)}\|_2 \right| \text{ [mm]}$$
   Relative pairwise checks cancel residual global camera pose bias and directly catch hole-pattern pitch errors.

### Stage 8 — Dimension & Geometry Verification *(PS2 Proposed)*
1. **Length ($L$), Width ($W$), Height ($H$):** Fit a Minimum-Area Oriented Bounding Box (`cv2.minAreaRect` in metric plane coordinates, or 3D OBB on depth points) to extract physical $(L_{\text{phys}}, W_{\text{phys}}, H_{\text{phys}})$ and compare $|\Delta L|, |\Delta W|, |\Delta H|$ against CAD nominal dimensions. ($H$ requires RGB-D, stereo, or multi-view triangulation.)
2. **Diameter ($D$):** For washers, circular holes, and cylindrical shafts, fit a least-squares ellipse/circle to projected metric contour points; compensate perspective ellipse eccentricity using plane tilt normal $\hat{\mathbf{n}}$ to recover major-axis physical diameter $D_{\text{phys}}$.
3. **Metric Area ($A_{\text{mm}^2}$):** Project every segmented pixel $(u, v)$ onto the calibrated CAD plane or depth surface using local Jacobian / pixel footprint $\text{GSD}(Z_{uv})^2 \sec\alpha_{uv}$:
   $$A_{\text{phys}} = \sum_{(u,v) \in \hat{M}_j} \left(\frac{Z_{uv}^2}{f_x f_y}\right) \frac{1}{\cos\alpha_{uv}} \text{ [mm}^2]$$
4. **Geometric Shape Deviation:**
   - **Symmetric Chamfer Distance (2D contour / 3D points):**
     $$d_{\text{Chamfer}}(P, Q) = \frac{1}{2|P|}\sum_{\mathbf{p}\in P} \min_{\mathbf{q}\in Q}\|\mathbf{p}-\mathbf{q}\|_2 + \frac{1}{2|Q|}\sum_{\mathbf{q}\in Q} \min_{\mathbf{p}\in P}\|\mathbf{p}-\mathbf{q}\|_2 \text{ [mm]}$$
   - **Hausdorff Distance (95th-percentile robustified $d_{H95}$):** Flags local weld bumps, bent flanges, or chipped corners without failing on single-pixel segmentation outliers.

### Stage 9 — Engineering Tolerance Evaluation *(PS2 Proposed)*
Each component class maps to configurable GD&T-style limits $(\tau_{\text{pos}}, \tau_{\text{rel}}, \tau_{\text{tilt}}, \tau_{\text{dim}}, \tau_{\text{shape}})$ plus an **uncertainty guardband** based on propagated calibration/depth uncertainty $\sigma_m$:
- **Clear Pass:** $|e_m| \le \tau_m - k_g \sigma_m$ for all metrics $m$.
- **Clear Fail:** $|e_m| > \tau_m + k_g \sigma_m$ for any metric $m$.
- **Guardband Review:** $\tau_m - k_g \sigma_m < |e_m| \le \tau_m + k_g \sigma_m$ (measurement error band straddles the specification limit $\rightarrow$ `REVIEW`).

### Stage 10 — Final Quality Inspection Decision Engine
Aggregates all component outcomes into an assembly-level verdict:
- **`FAIL`:** Any visible component is **`ABSENT`** (missing), **or** any component exceeds positional, angular, dimensional, or geometric tolerance beyond the guardband.
- **`REVIEW`:** Zero `FAIL` conditions, **and** at least one component has `REVIEW_REQUIRED` (occlusion, low registration quality, uncalibrated scale, or guardband uncertainty).
- **`PASS`:** All visible CAD components are `PRESENT` and strictly within calibrated GD&T tolerances (with `NOT_VISIBLE` occluded parts logged separately and never penalized as missing or out-of-spec).

---

## 4. Worked Sample Calculations & Configurable Tolerance Example

### 4.1 Worked Sample Calculation 1 — Displaced Fastener (`TestCase1 / BG_00_TestImage2.png`)
Consider `large_washer_1` (`sv=10`) and `hex nut ...1.021` (`sv=24`) in `TestCase1` (`4032×3024` pixels). Assume a calibrated camera with $f_x = f_y = 3200\text{ px}$ viewing the front plate at depth $Z = 480\text{ mm}$ perpendicular to the optical axis ($\alpha \approx 0^\circ$):
1. **Pixel-to-mm Ground Sampling Distance (GSD):**
   $$\text{GSD} = \frac{Z}{f_x} = \frac{480\text{ mm}}{3200\text{ px}} = 0.15\text{ mm/px}$$
2. **Observed Displacement (Measured in Phase 5):**
   - `large_washer_1` shifted by $(\Delta u, \Delta v) = (2, 50)\text{ px}$ ($\|\Delta \mathbf{u}\|_2 = 50.04\text{ px}$).
   - `hex nut ...1.021` shifted by $(\Delta u, \Delta v) = (75, 22)\text{ px}$ ($\|\Delta \mathbf{u}\|_2 = 78.16\text{ px}$).
3. **Metric Position Error (Assuming Planar Calibration):**
   $$e_{\text{pos, washer}} = 50.04\text{ px} \times 0.15\text{ mm/px} = \mathbf{7.51\text{ mm}}$$
   $$e_{\text{pos, nut}} = 78.16\text{ px} \times 0.15\text{ mm/px} = \mathbf{11.72\text{ mm}}$$
4. **Tolerance Evaluation:** Against a fastener positional tolerance $\tau_{\text{pos}} = 1.50\text{ mm}$ (with $\sigma_{\text{pos}} = 0.25\text{ mm}$), $7.51\text{ mm} > 1.50 + 2(0.25)\text{ mm} \implies$ **`FAIL` (Out-of-Position)**.

### 4.2 Worked Sample Calculation 2 — Washer Diameter & Area Verification
Suppose a segmented physical washer contour has fitted circle diameter $D_{\text{px}} = 162.0\text{ px}$ and segmented mask area $A_{\text{px}} = 20{,}612\text{ px}$ (excluding inner bolt overlap or via fitted outer/inner radii $R_{\text{out}} = 81.0\text{ px}, R_{\text{in}} = 43.0\text{ px}$) at $\text{GSD} = 0.15\text{ mm/px}$:
- **Outer Diameter:** $D_{\text{phys}} = 162.0 \times 0.15 = \mathbf{24.30\text{ mm}}$ (vs. nominal M12/large washer $D_{\text{CAD}} = 24.00\text{ mm} \implies \Delta D = +0.30\text{ mm}$).
- **Annular Area:** $A_{\text{phys}} = \pi (R_{\text{out}}^2 - R_{\text{in}}^2) \cdot \text{GSD}^2 = \pi (81^2 - 43^2) \times 0.15^2 = 14{,}803 \times 0.0225 = \mathbf{333.1\text{ mm}^2}$.
- Against washer dimensional tolerance $\tau_D = \pm 0.50\text{ mm}$, $|+0.30| \le 0.50 - 0.10 \implies$ **`PASS`**.

### 4.3 Configurable Engineering Tolerance Profile (YAML Example)

```yaml
metrology_tolerances:
  guardband_sigma_k: 2.0
  classes:
    structural_weldment:        # Box, Side cover-1, slanted_plate
      position_mm: 2.5
      relative_neighbour_mm: 2.0
      tilt_deg: 2.0
      length_width_mm: 2.5
      height_mm: 3.0
      chamfer_shape_mm: 1.5
    fastener_m8_m10:            # Hex bolts and nuts
      position_mm: 1.5
      relative_neighbour_mm: 1.2
      tilt_deg: 3.0             # Detects cross-threading / unseated bolts
      hex_symmetry_order: 6     # Spin modulo 60 deg (optional torque-mark check)
      diameter_mm: 0.6
      chamfer_shape_mm: 0.8
    washer:                     # Large and small washers
      position_mm: 1.5
      relative_neighbour_mm: 1.5
      tilt_deg: 3.0
      diameter_mm: 0.5
      area_pct: 8.0
      chamfer_shape_mm: 0.8
```

---

## 5. Limitations, Proposed Solutions & Future Improvements

| Challenge / Limitation | Impact on PS2 Metrology | Proposed Engineering Solution |
|---|---|---|
| **Single Uncalibrated Monocular Input** | Cannot recover true mm scale or $Z$-depth/height $H$. | Require Zhang camera calibration ($K, \mathbf{d}$) plus RGB-D sensor, stereo rig, or certified fixture fiducial scale. |
| **Specular Reflections on Zinc Fasteners** | Active ToF/structured-light RGB-D cameras suffer multipath dropouts or holes on shiny silver bolt heads. | Use cross-polarized ring illumination or multi-view calibrated stereo RGB + shape-from-CAD priors. |
| **Occluded / Back-Side Components (`NOT_VISIBLE`)** | Single camera view hides 56%–75% of parts (`18/32` in TC1, `24/32` in TC2). | Multi-camera inspection booth or robotic turntable capturing 4–6 calibrated views fused into a single 3D assembly state. |
| **Concentric Bolt-Over-Washer Occlusion** | Inner bolt obscures the washer's inner bore, biasing pixel-area sums. | Fit outer circle exclusively to exposed outer washer arc + subtract CAD/detected inner bolt footprint. |
| **Hand-Welded Sheet-Metal Tolerances** | Physical welded seams (`TestCase2` left edge) deviate from sharp B-Rep edges, increasing false positives if tolerances are overly tight. | Use class-specific tolerances (`2.5 mm` for weldments vs. `0.5 mm` for machined fasteners) and 95th-percentile Hausdorff instead of raw max Hausdorff. |
| **Domain Shift for AI Segmentation** | Standard COCO-pretrained Mask R-CNN does not recognize CAD-specific M8/M10 hardware classes reliably. | Fine-tune Mask R-CNN / Mask2Former on synthetic Blender/CAD domain-randomized renders + active learning on real factory captures. |

