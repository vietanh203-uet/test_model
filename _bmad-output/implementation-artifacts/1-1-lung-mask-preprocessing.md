# Story 1.1: Lung Mask Preprocessing from CT Scans

**Status:** ready-for-dev  
**Epic:** 1 — Data Engineering Pipeline (MATLAB)  
**Story ID:** 1.1  
**Phase:** MVP  
**Date Created:** 2026-04-08

---

## Story

As a researcher,  
I want to preprocess LIDC-IDRI CT scan volumes into 64×64×64 binary lung segmentation masks,  
so that I have realistic lung geometry as the baseline for synthetic injury generation.

---

## Acceptance Criteria

**AC1 — Core output:**  
**Given** a CT DICOM/NIfTI export from 3D Slicer  
**When** I run `matlab/preprocess_lung.m` with a valid input path and output directory  
**Then** a `lung_mask_64.npy` file is written at `<output_dir>/lung_mask_64.npy`  
**And** the array has shape `[64, 64, 64]`, dtype `uint8`, values exclusively 0 or 1

**AC2 — Coordinate mapping:**  
**Given** voxel coordinates `(x, y, z)` in LIDC-IDRI space  
**When** the mapping is applied  
**Then** the EIT voxel index is computed as `ix = round(x + 180)`, `iy = round(y + 180)`, `iz = round(z - 20)`  
**And** only indices in range `[0, 63]` for all three axes are kept (boundary clipping applied)

**AC3 — No hardcoded paths:**  
**Given** the script is run  
**When** reviewing the source  
**Then** no absolute paths appear anywhere — all paths are function arguments or configurable parameters

**AC4 — Error handling:**  
**Given** an invalid or missing DICOM/NIfTI path  
**When** preprocessing is invoked  
**Then** MATLAB raises a descriptive `error()` message including the file path string  
**And** no partial `lung_mask_64.npy` file is left on disk (write atomically or delete on error)

**AC5 — Comments and documentation:**  
**Given** the completed script  
**When** reviewed  
**Then** each major processing stage has an inline comment describing what it does and why (NFR-M1)

---

## Tasks / Subtasks

- [ ] **Task 1: Implement DICOM/NIfTI reader** (AC1, AC5)
  - [ ] Use `dicomread` / `niftiread` or `medicalVolume` (R2022b+) to load CT volume
  - [ ] Extract voxel data as 3D array; record voxel spacing for coordinate calculation
  - [ ] Add inline comment for reader choice rationale

- [ ] **Task 2: Apply coordinate mapping and resample to 64³** (AC1, AC2)
  - [ ] Apply mapping: `ix = round(x + 180)`, `iy = round(y + 180)`, `iz = round(z - 20)`
  - [ ] Clip all indices to `[0, 63]` — discard out-of-range voxels
  - [ ] Binarize result: any voxel with lung label → 1, background → 0
  - [ ] Verify output array size is exactly `[64, 64, 64]`

- [ ] **Task 3: Export to `.npy` format** (AC1)
  - [ ] Use `writeNPY()` from `npy-matlab` library OR hand-written NPY writer
  - [ ] Write header: dtype `uint8`, shape `[64, 64, 64]`, C-order
  - [ ] Verify exported file loads correctly in Python: `np.load('lung_mask_64.npy').shape == (64, 64, 64)`

- [ ] **Task 4: Input validation and error handling** (AC3, AC4)
  - [ ] Validate input path exists before reading: `if ~exist(input_path, 'file')`
  - [ ] Raise `error('preprocess_lung: input file not found: %s', input_path)` with path
  - [ ] Ensure output is written only after successful processing (no orphan files)
  - [ ] Validate output array is non-empty (sum of values > 0) — warn if empty mask

- [ ] **Task 5: CLI-style function signature** (AC3)
  - [ ] Implement as function: `preprocess_lung(input_path, output_dir)`
  - [ ] Add usage comment at top: `% Usage: preprocess_lung('/path/to/ct.nii', '/path/to/output/')`
  - [ ] Ensure `output_dir` is created if it does not exist (`mkdir(output_dir)` with exist check)

- [ ] **Task 6: Initial `docs/matlab_setup.md` stub** (NFR-Rep2)
  - [ ] Create `docs/matlab_setup.md` with sections: MATLAB version, EIDORS install, netgen install, `npy-matlab` install
  - [ ] Document which MATLAB toolboxes are required (Image Processing Toolbox for `niftiread`)
  - [ ] Note Windows-specific netgen PATH issue (document fix even at stub stage)

---

## Dev Notes

### Project Structure — Files to Create / Touch

```
matlab/
└── preprocess_lung.m          ← CREATE (this story's primary deliverable)

docs/
└── matlab_setup.md            ← CREATE (stub, to be expanded in Epic 7)
```

No Python files are touched in this story. This is a pure MATLAB deliverable.

### Architectural Constraints (MUST follow)

**B1 — MATLAB ↔ Python Boundary** [Source: architecture.md § Architectural Boundaries]
- This script lives entirely in `matlab/` — no Python imports, no cross-language calls
- Output is **file-system only**: `lung_mask_64.npy` written to `<output_dir>/`
- Python code reads this file in `dataset/eit_dataset.py` — the two scripts never call each other

**Coordinate Mapping (canonical, must match exactly):**
```matlab
ix = round(x + 180);   % LIDC-IDRI X → EIT grid [0..63]
iy = round(y + 180);   % LIDC-IDRI Y → EIT grid [0..63]
iz = round(z - 20);    % LIDC-IDRI Z → EIT grid [0..63]
```
[Source: research-documents.md § Technical Notes, architecture.md B1]

**No hardcoded paths (NFR-M2):** All paths must be parameters.  
**Inline comments required on all processing stages (NFR-M1).**

### NPY Export in MATLAB

The `.npy` format is NumPy's binary array format. MATLAB has no native support. Use one of:

**Option A (recommended):** [`npy-matlab`](https://github.com/kwikteam/npy-matlab) — `writeNPY(array, filename)`
- Install: copy `writeNPY.m` and `constructNPYheader.m` to `matlab/` or MATLAB path
- Verify in Python: `np.load(path).shape`, `arr.dtype == np.uint8`

**Option B (fallback):** Write a minimal NPY v1.0 header manually:
```matlab
% NPY v1.0 header for uint8 [64,64,64] C-order
fid = fopen(filepath, 'wb');
header_str = sprintf("{'descr': '|u1', 'fortran_order': False, 'shape': (64, 64, 64)} ");
% pad to 64-byte boundary (magic 6 + version 2 + header_len 2 = 10 bytes prefix)
% full implementation: see numpy format spec
```
Option A is strongly preferred — use `npy-matlab`.

### Input Format Details

**Source data:** LIDC-IDRI CT volumes exported from **3D Slicer** as DICOM or NIfTI.  
[Source: research-documents.md § Data Sources]

- 3D Slicer exports lung segmentation as a **binary label volume** (not the raw CT HU values)
- Input to `preprocess_lung.m` is the **segmentation mask** export, not the raw CT scan
- Voxel dimensions vary per scan — coordinate mapping normalizes to 360³ intermediate space before resampling to 64³

**MATLAB reader options:**
- `niftiread(filepath)` — requires Image Processing Toolbox (R2017b+)
- `medicalVolume(filepath)` — requires Medical Imaging Toolbox (R2022b+), supports DICOM series
- `dicomread` family — for single DICOM files
- Recommend `niftiread` as primary (NIfTI is standard 3D Slicer export)

### Output Format Spec

```
lung_mask_64.npy
  shape:  (64, 64, 64)
  dtype:  uint8
  values: {0, 1}  — 1 = lung tissue present, 0 = background
  order:  C-contiguous (row-major)
```

Verify with Python after export:
```python
import numpy as np
mask = np.load('lung_mask_64.npy')
assert mask.shape == (64, 64, 64)
assert mask.dtype == np.uint8
assert set(np.unique(mask)).issubset({0, 1})
```

### Downstream Dependencies (Do NOT break)

- `Story 1.3` (Synthetic Injury Generation) reads `lung_mask_64.npy` as the base mask
- `Story 1.4` (Dataset Export, `mat2npy.m`) expects `lung_mask_64.npy` in each sample folder
- `Story 2.3` (`EITDataset`) loads `lung_mask_64.npy` and expects shape `(64,64,64)` dtype `uint8`

**Shape/dtype contract is frozen** — changing it breaks all downstream stories.

### Conductivity Context (for understanding, not implementation here)

Healthy lung conductivity in EIDORS: `σ_lung = random [0.05–0.15] S/m ±5%`  
Injury: `σ_injury = 0.01 S/m` (air — pneumothorax) or `0.3 S/m` (fluid — consolidation)  
[Source: research-documents.md § Simulation Tools]  
This context is used in Story 1.2 and 1.3; not needed for preprocessing but useful for understanding the pipeline.

### Common Pitfalls to Avoid

1. **Do NOT confuse the raw CT HU volume with the segmentation mask** — `preprocess_lung.m` takes the label mask, not the CT scan itself
2. **Do NOT use Fortran-order (column-major) when writing NPY** — Python's `np.load` defaults to C-order; mismatch causes transposed volumes silently
3. **Do NOT hardcode `[0, 63]` clipping as `floor` or `ceil`** — use `round()` exactly per coordinate mapping spec
4. **Do NOT skip empty-mask validation** — a silent all-zero mask propagates as a valid-looking file and corrupts training data

### Relevant FRs

- **FR1:** Researcher can preprocess CT scan volumes into 64×64×64 lung segmentation masks [Source: prd.md FR Area 1]

### References

- [Source: research-documents.md § Technical Notes] — coordinate mapping formula
- [Source: research-documents.md § Data Sources] — LIDC-IDRI, 3D Slicer workflow
- [Source: research-documents.md § Simulation Tools] — EIDORS version, conductivity values
- [Source: architecture.md § Architectural Boundaries B1] — MATLAB ↔ Python file-system contract
- [Source: architecture.md § Naming Patterns P1] — file naming: `snake_case.m`
- [Source: epics/epic-01-data-pipeline.md § Story 1.1] — acceptance criteria and task list
- [Source: prd.md § FR1, NFR-M1, NFR-M2, NFR-Rep2] — functional and non-functional requirements

---

## Dev Agent Record

### Agent Model Used

Claude Sonnet 4.6

### Debug Log References

_None yet_

### Completion Notes List

_None yet_

### File List

_To be populated by dev agent upon completion:_

- `matlab/preprocess_lung.m` — created
- `docs/matlab_setup.md` — created (stub)
