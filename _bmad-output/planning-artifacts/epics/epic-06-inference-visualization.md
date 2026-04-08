# Epic 6: Inference & Visualization

**Status:** Not Started  
**Phase:** MVP (Stories 6.1–6.3); Story 6.4 = Growth  
**FRs Covered:** FR22, FR23, FR24, FR25, FR26, FR27, FR28 (Growth)  
**NFRs Covered:** NFR-P1  
**Dependencies:** Epic 3 (model), Epic 4 (checkpointing)

---

## Epic Goal

Implement the inference pipeline for new EIT voltage inputs and the 2D slice visualization tools for paper figures. Inference must produce machine-readable outputs; visualization must produce publication-ready PNG/PDF/SVG figures.

---

## Stories

### Story 6.1: Single-Sample and Batch Inference

**As a** researcher,  
**I want** to run inference on new EIT voltage inputs and receive reconstructed volumes and predictions,  
**So that** I can use the trained model on unseen data and produce inputs for downstream analysis.

**Acceptance Criteria:**

**Given** a `voltage_208.npy` file and pretrained weights  
**When** `python inference.py --input path/to/voltage_208.npy --weights path/to/model.pth`  
**Then** outputs are saved to `outputs/inference_{timestamp}/`:  
- `recon_volume.npy` — shape `[64,64,64]`, float32  
- `seg_mask.npy` — shape `[64,64,64]`, uint8, binarized at threshold 0.5  
- `result.json` — `{"severity_grade": int, "confidence": float, "inference_time_ms": float}`

**Given** `python inference.py --input-dir path/to/voltages/ --weights path/to/model.pth`  
**When** batch inference runs  
**Then** each `.npy` file in the directory is processed independently  
**And** outputs are saved to `outputs/inference_batch_{timestamp}/{sample_name}/`  
**And** a `batch_summary.csv` is written with columns: `sample_id, severity_grade, confidence, inference_time_ms`

**Given** a single sample  
**When** inference runs on CUDA GPU  
**Then** total time (file load + forward + save) ≤ 500ms (NFR-P1)

**Tasks:**
- [ ] Implement `inference.py` with `argparse`: `--input`, `--input-dir`, `--weights`, `--output-dir`, `--threshold`
- [ ] Load voltage, apply normalization (same as training), run forward pass
- [ ] Binarize seg output at configurable threshold (default 0.5)
- [ ] Write `recon_volume.npy`, `seg_mask.npy`, `result.json`
- [ ] Batch mode: iterate directory, produce per-sample folders + `batch_summary.csv`
- [ ] Measure and report inference time per sample

**Estimated Effort:** Medium (2–3 days)

---

### Story 6.2: 2D Slice Visualization with Injury Overlay

**As a** researcher,  
**I want** to generate 2D slice visualizations with injury mask overlay for all three anatomical planes,  
**So that** I can inspect model outputs and produce figures for the paper.

**Acceptance Criteria:**

**Given** a `recon_volume.npy` and optionally `seg_mask.npy`  
**When** `python visualize.py --sample sample_00001`  
**Then** axial, sagittal, and coronal mid-plane slices are generated as separate PNG files  
**And** if `seg_mask.npy` is provided, injury region is overlaid in a distinct color (e.g., red, α=0.4)  
**And** colormap is configurable via `--colormap` argument (default: `jet`)  
**And** images are saved to `outputs/viz_{sample_id}/`: `axial.png`, `sagittal.png`, `coronal.png`

**Given** `--slice N` argument  
**When** visualization runs  
**Then** slice N (not mid-plane) is rendered for each plane

**Tasks:**
- [ ] Implement `visualize.py` with `argparse`: `--sample`, `--slice`, `--colormap`, `--output-dir`
- [ ] Load `recon_volume.npy` and `seg_mask.npy` from sample directory
- [ ] Extract and render axial/sagittal/coronal slices using matplotlib
- [ ] Overlay injury mask with configurable transparency
- [ ] Save PNG files at 300 DPI (publication ready per NFR-implied quality)

**Estimated Effort:** Small (1–2 days)

---

### Story 6.3: Side-by-Side Comparison Figures

**As a** researcher,  
**I want** to generate side-by-side predicted vs. ground truth figures,  
**So that** I can create the main result figures for the paper.

**Acceptance Criteria:**

**Given** a sample with ground truth masks and inference outputs  
**When** `python visualize.py --sample sample_00001 --compare`  
**Then** a 2×3 grid figure is produced (rows: predicted, ground truth; columns: axial, sagittal, coronal)  
**And** figure is saved as `comparison_{sample_id}.png`, `.pdf`, `.svg`

**Given** `--export-formats PNG PDF SVG`  
**When** visualization runs  
**Then** the specified formats are all produced in the output directory

**Tasks:**
- [ ] Add `--compare` flag to `visualize.py`
- [ ] Load ground truth `recon_target` and `injury_mask_64.npy` alongside inference outputs
- [ ] Generate `matplotlib.gridspec` 2×3 layout
- [ ] Export in all requested formats with configurable DPI (default 300)

**Estimated Effort:** Small (1–2 days)

---

### Story 6.4: 3D Volumetric Rendering *(Growth)*

**As a** researcher,  
**I want** to generate 3D volumetric renders of reconstruction output and injury segmentation,  
**So that** I can produce supplementary figures and enhanced visualizations for the paper.

**Acceptance Criteria:**

**Given** a `recon_volume.npy` and `seg_mask.npy`  
**When** `python visualize.py --sample sample_00001 --3d`  
**Then** a 3D volumetric render is saved as a PNG/HTML file  
**And** injury segmentation is rendered as a transparent overlay on the lung volume

**Tasks:**
- [ ] Choose 3D rendering library (e.g., vedo, pyvista, or plotly volume trace)
- [ ] Implement volume render with injury overlay
- [ ] Export as PNG (static) and optional HTML (interactive)

**Estimated Effort:** Medium (3–5 days) — Growth phase

---

## Epic Acceptance (Definition of Done)

- [ ] `python inference.py --input voltage_208.npy --weights model.pth` produces all 3 outputs
- [ ] Batch inference produces per-sample folders and `batch_summary.csv`
- [ ] Single-sample inference time ≤ 500ms on CUDA GPU (NFR-P1)
- [ ] `python visualize.py --sample sample_00001` produces 3 PNG slice files
- [ ] `--compare` flag produces publication-ready 2×3 comparison figure in PNG/PDF/SVG
- [ ] All output files use `float32` for volumes, `uint8` for masks (machine-readable)
- [ ] No hardcoded paths in `inference.py` or `visualize.py` (NFR-M2)
