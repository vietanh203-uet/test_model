# Epic 1: Data Engineering Pipeline (MATLAB)

**Status:** Not Started  
**Phase:** MVP  
**FRs Covered:** FR1, FR2, FR3, FR4, FR5, FR6  
**NFRs Covered:** NFR-P3, NFR-Rep2  
**Dependencies:** None (first epic)

---

## Epic Goal

Build the complete MATLAB-based data engineering pipeline that transforms CT scan volumes and EIDORS FEM simulations into the canonical `.npy` dataset format consumed by the Python ML pipeline. This epic establishes the MATLAB ↔ Python file-system boundary (B1).

---

## Stories

### Story 1.1: Lung Mask Preprocessing from CT Scans

**As a** researcher,  
**I want** to preprocess LIDC-IDRI CT scan volumes into 64×64×64 binary lung segmentation masks,  
**So that** I have realistic lung geometry as the baseline for synthetic injury generation.

**Acceptance Criteria:**

**Given** a CT DICOM/NIfTI export from 3D Slicer  
**When** I run `matlab/preprocess_lung.m`  
**Then** a `lung_mask_64.npy` file `[64,64,64,uint8]` is produced with values 0 or 1 only  
**And** the coordinate mapping `ix=round(x+180), iy=round(y+180), iz=round(z-20)` is applied correctly  
**And** the function accepts a configurable output directory path (no hardcoded paths)

**Given** an invalid DICOM path or unsupported format  
**When** preprocessing is invoked  
**Then** MATLAB raises a descriptive error message including the file path  
**And** no partial output files are written

**Tasks:**
- [ ] Implement `matlab/preprocess_lung.m` with 3D Slicer DICOM/NIfTI reader
- [ ] Apply coordinate mapping formula to align LIDC-IDRI space to EIT voxel grid
- [ ] Export `lung_mask_64.npy` via `matToNpy` or equivalent
- [ ] Add inline comments documenting each processing stage (NFR-M1)
- [ ] Document MATLAB + EIDORS + netgen installation steps in `docs/matlab_setup.md`

**Estimated Effort:** Medium (3–5 days)

---

### Story 1.2: EIDORS FEM Forward Simulation

**As a** researcher,  
**I want** to simulate EIT forward measurements using the `adult_male_grychtol2016a_1x32` FEM model,  
**So that** each lung conductivity distribution produces a realistic 208-measurement voltage vector.

**Acceptance Criteria:**

**Given** a lung conductivity distribution (from healthy mask with optional injury modification)  
**When** I run the EIDORS forward solver via `matlab/Grychtol2016.m`  
**Then** a `voltage_208.npy` file `[208, float32]` is produced using adjacent-adjacent electrode protocol  
**And** the FEM mesh uses exactly 16 electrodes and 208 measurements  
**And** output voltages are in physically plausible range (no NaN/Inf values)

**Given** EIDORS is not on MATLAB path  
**When** simulation is invoked  
**Then** a clear error states "EIDORS not found — see docs/matlab_setup.md"

**Tasks:**
- [ ] Implement `matlab/Grychtol2016.m` loading `adult_male_grychtol2016a_1x32` mesh
- [ ] Configure adjacent-adjacent measurement protocol (208 measurements)
- [ ] Implement forward solve and export voltage vector as `float32`
- [ ] Add path guard with helpful error message for missing EIDORS
- [ ] Log simulation parameters (mesh name, electrode count, protocol) to console

**Estimated Effort:** Medium (3–5 days)

---

### Story 1.3: Synthetic Injury Generation and Label Assignment

**As a** researcher,  
**I want** to generate synthetic injury regions with severity labels,  
**So that** I have labeled training data covering the full severity spectrum (0–3).

**Acceptance Criteria:**

**Given** a healthy lung mask  
**When** I call the injury generation function with configurable parameters (location, shape, extent)  
**Then** an `injury_mask_64.npy` file `[64,64,64,uint8]` is produced representing the injury region  
**And** a `severity_label.txt` file is written with a single integer 0–3

**Given** configurable injury criteria thresholds (extent/coverage percentages)  
**When** severity label is assigned  
**Then** label 0 = no injury, 1 = mild (<10% lung volume), 2 = moderate (10–30%), 3 = severe (>30%)  
**And** thresholds are configurable parameters (not hardcoded)

**Tasks:**
- [ ] Implement injury region synthesis with parameterized location/shape/extent in `Grychtol2016.m` or separate script
- [ ] Implement severity label assignment based on injury extent thresholds
- [ ] Validate output masks: binary values, non-empty when severity > 0, zero mask when severity = 0
- [ ] Document severity criteria in inline comments and `docs/matlab_setup.md`

**Estimated Effort:** Medium (2–4 days)

---

### Story 1.4: Dataset Export and Batch Simulation

**As a** researcher,  
**I want** to export paired samples to the canonical `.npy` format and run batch simulation,  
**So that** I can generate a large dataset efficiently within thesis timeline constraints.

**Acceptance Criteria:**

**Given** a configured simulation run (N samples, output directory)  
**When** I run `matlab/mat2npy.m` in batch mode  
**Then** each sample is exported to `data/sample_XXXXX/` with all four files: `voltage_208.npy`, `lung_mask_64.npy`, `injury_mask_64.npy`, `severity_label.txt`

**Given** a 4-core machine with MATLAB Parallel Computing Toolbox  
**When** batch simulation runs with `parfor`  
**Then** throughput reaches ≥ 5 samples/minute (NFR-P3)  
**And** failed individual samples are logged with error but do not abort the batch

**Given** an existing sample directory  
**When** batch simulation is re-run with `--resume` flag  
**Then** existing complete samples are skipped without re-computation

**Tasks:**
- [ ] Implement `matlab/mat2npy.m` with canonical sample folder structure
- [ ] Add `parfor` batch loop with configurable N and output path
- [ ] Implement resume logic: skip samples where all 4 files already exist
- [ ] Log per-sample success/failure to a `batch_log.txt` file
- [ ] Validate all 4 output files exist and have correct shapes after export

**Estimated Effort:** Medium (2–4 days)

---

## Epic Acceptance (Definition of Done)

- [ ] `matlab/preprocess_lung.m` produces valid `lung_mask_64.npy` from LIDC-IDRI input
- [ ] `matlab/Grychtol2016.m` produces valid `voltage_208.npy` using correct FEM model
- [ ] `matlab/mat2npy.m` exports canonical 4-file sample folders
- [ ] Batch simulation achieves ≥ 5 samples/minute on 4-core machine (`parfor`)
- [ ] `docs/matlab_setup.md` complete enough to follow from scratch (NFR-Rep2)
- [ ] Independent researcher can run full pipeline following `matlab_setup.md` (≤ 90 min setup)
- [ ] No hardcoded absolute paths in any MATLAB script (NFR-M2)
