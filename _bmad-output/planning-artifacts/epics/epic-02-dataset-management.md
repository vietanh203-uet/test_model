# Epic 2: Dataset Management & Validation

**Status:** Not Started  
**Phase:** MVP  
**FRs Covered:** FR7, FR8, FR9  
**NFRs Covered:** NFR-R2, NFR-R4, NFR-Rep4  
**Dependencies:** Epic 1 (canonical `.npy` samples must exist)

---

## Epic Goal

Build the Python dataset management layer: fixed stratified splits, integrity validation, and the `EITDataset` PyTorch loader with online normalization and configurable augmentation. This epic establishes the data contract that all downstream ML components depend on.

---

## Stories

### Story 2.1: Fixed Stratified Train/Val/Test Split Generation

**As a** researcher,  
**I want** to generate and permanently fix the dataset splits as CSV manifests,  
**So that** all experiments use identical data partitioning and results are reproducible.

**Acceptance Criteria:**

**Given** a directory of `sample_XXXXX/` folders with `severity_label.txt` files  
**When** I run the split generation script with a documented seed  
**Then** `splits/train.csv`, `splits/val.csv`, `splits/test.csv` are created with `sample_id` column  
**And** splits are stratified by severity label (0–3) to maintain class balance  
**And** default ratio is 70/15/15 (train/val/test), configurable via CLI args  
**And** the generation seed is printed to stdout and recorded in a `splits/split_metadata.json`

**Given** `splits/*.csv` files already exist  
**When** split generation is re-run  
**Then** the script refuses to overwrite without explicit `--force` flag  
**And** prints a warning: "Splits already exist. Use --force to regenerate."

**Tasks:**
- [ ] Implement `dataset/generate_splits.py` with stratified split logic
- [ ] Write `splits/train.csv`, `splits/val.csv`, `splits/test.csv` (col: `sample_id`)
- [ ] Write `splits/split_metadata.json` with seed, date, ratios, class distribution
- [ ] Add overwrite protection (`--force` flag)
- [ ] Verify stratification: class distribution in each split printed to stdout

**Estimated Effort:** Small (1–2 days)

---

### Story 2.2: Dataset Integrity Validation

**As a** researcher,  
**I want** to validate dataset integrity with a single command before training begins,  
**So that** silent training failures from missing or malformed samples are prevented.

**Acceptance Criteria:**

**Given** a dataset root directory and splits CSV  
**When** I run `python dataset/validate_setup.py --samples 5`  
**Then** the script checks: all 4 files exist per sample, `voltage_208.npy` shape is `[208]` dtype `float32`, `lung_mask_64.npy` shape is `[64,64,64]` dtype `uint8`, `injury_mask_64.npy` shape is `[64,64,64]` dtype `uint8`, `severity_label.txt` contains integer 0–3  
**And** a summary report is printed: N samples checked, M errors found, list of failing sample IDs

**Given** any sample fails validation  
**When** validation completes  
**Then** exit code is non-zero  
**And** each error is reported as: `[ERROR] sample_00042/voltage_208.npy: expected shape (208,), got (207,)`

**Given** all samples pass validation  
**When** validation completes  
**Then** prints: "✓ Dataset validation passed: N samples OK"  
**And** exit code is 0

**Tasks:**
- [ ] Implement `dataset/validate_setup.py` with per-file shape/dtype checks
- [ ] Implement severity label range check (0–3 integer)
- [ ] Report per-error messages with sample ID and expected vs actual values
- [ ] Exit with non-zero status on any error (enables CI pre-training gate)
- [ ] Add `--splits` argument to validate only samples listed in a specific CSV

**Estimated Effort:** Small (1–2 days)

---

### Story 2.3: EITDataset PyTorch Loader

**As a** researcher,  
**I want** a production-ready `EITDataset` PyTorch loader with online normalization and configurable augmentation,  
**So that** the training and evaluation pipelines receive correctly formatted, augmented tensors.

**Acceptance Criteria:**

**Given** a split CSV and dataset root path  
**When** `EITDataset` is instantiated  
**Then** `len(dataset)` returns the number of samples in the CSV  
**And** `dataset[i]` returns a dict: `{"voltage": Tensor[208], "recon_target": Tensor[64,64,64], "seg_target": Tensor[1,64,64,64], "cls_target": int, "sample_id": str}`

**Given** `augmentation.voltage_noise_sigma > 0` in config  
**When** `dataset[i]` is called in training mode  
**Then** Gaussian noise with σ = config value is added to voltage tensor  
**And** noise is NOT applied when dataset is in eval mode (`dataset.eval()`)

**Given** a missing sample file  
**When** `dataset[i]` is called  
**Then** `FileNotFoundError` is raised with the full missing file path in the message (pattern P8)

**Given** any sample  
**When** `dataset[i]` returns voltage  
**Then** voltage is normalized online (z-score or min-max — documented in config-reference.md)

**Tasks:**
- [ ] Implement `dataset/eit_dataset.py` — `EITDataset(root, split_csv, config, train=True)`
- [ ] Online z-score normalization of voltage in `__getitem__`
- [ ] Gaussian noise augmentation gated by `config.augmentation.voltage_noise_sigma`
- [ ] `.train()` / `.eval()` mode toggle (controls augmentation)
- [ ] All tensor shapes annotated with comments per pattern P2
- [ ] Unit tests in `tests/test_dataset.py`: shape, dtype, split size, augmentation on/off, FileNotFoundError

**Estimated Effort:** Medium (2–3 days)

---

## Epic Acceptance (Definition of Done)

- [ ] `splits/train.csv`, `splits/val.csv`, `splits/test.csv` generated and committed to Git
- [ ] `splits/split_metadata.json` documents seed, date, and class distribution
- [ ] `python dataset/validate_setup.py` exits 0 on valid dataset, non-zero on errors
- [ ] `EITDataset` returns correct tensor shapes and dtypes for all 4 outputs
- [ ] Gaussian noise augmentation toggled by config and train/eval mode
- [ ] `tests/test_dataset.py` passes CPU-only (no GPU, no real data files required)
- [ ] No hardcoded paths in any Python file (NFR-M2)
