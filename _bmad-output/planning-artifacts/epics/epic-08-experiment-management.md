# Epic 8: Experiment Management & Tracking

**Status:** Not Started  
**Phase:** MVP (established in Epic 4, maintained throughout)  
**FRs Covered:** FR34, FR35, FR36, FR37  
**NFRs Covered:** NFR-R4, NFR-Rep4  
**Dependencies:** Epic 4 (MLflow integrated in trainer)

---

## Epic Goal

Establish the experiment management infrastructure and practices: experiment config versioning, MLflow/TensorBoard metric logging, multi-run comparison, and GitHub Actions CI for regression detection. This is a cross-cutting epic — its foundations are laid in Epic 4 and the practices apply to all epics.

---

## Stories

### Story 8.1: Experiment Config System and Versioning

**As a** researcher,  
**I want** a structured configs directory with experiment config files and version control,  
**So that** every training run is fully reproducible from its config file alone.

**Acceptance Criteria:**

**Given** `configs/phase1_baseline.yaml`  
**When** reviewed  
**Then** all P3 mandatory keys are present: `seed`, `phase`, `data.dataset_root`, `data.splits_dir`, `model`, `training`, `output_dir`  
**And** experiment-specific fields are documented with inline YAML comments

**Given** a completed training run with config `phase2_multitask.yaml`  
**When** output directory is inspected  
**Then** `outputs/phase2_multitask_{timestamp}/config.yaml` is an exact copy of the config used  
**And** config copy is written before training starts (not after) — failure before training does not produce empty output dir

**Given** three canonical experiment configs  
**When** reviewed in `configs/`  
**Then** `phase1_baseline.yaml`, `phase2_multitask.yaml`, and `phase3_full.yaml` all exist  
**And** each config isolates only the fields that differ from the baseline (comments document differences)

**Tasks:**
- [ ] Create `configs/phase1_baseline.yaml` with all P3 mandatory keys + comments
- [ ] Create `configs/phase2_multitask.yaml` (phase: 2, adjust loss weights if needed)
- [ ] Create `configs/phase3_full.yaml` (phase: 3)
- [ ] Confirm config copy logic in `train.py` writes before epoch 1
- [ ] Write `docs/config-reference.md` documenting all fields (also covers NFR-M1)

**Estimated Effort:** Small (1 day)

---

### Story 8.2: MLflow Experiment Tracking and Multi-Run Comparison

**As a** researcher,  
**I want** to log all experiment metrics and hyperparameters to MLflow and compare runs,  
**So that** I can identify the best-performing configuration across ablation experiments.

**Acceptance Criteria:**

**Given** a training run  
**When** training completes  
**Then** MLflow logs: all config params as `mlflow.log_params()`, per-epoch metrics per P5 key convention  
**And** best checkpoint path is logged as `mlflow.log_artifact()`  
**And** final val metrics are logged as summary metrics (not just per-epoch)

**Given** multiple completed experiment runs  
**When** `mlflow ui` is launched  
**Then** all runs are visible, sortable by `val_ssim_recon` and `val_dice_seg`  
**And** parameter diff between runs is visible

**Given** TensorBoard fallback (MLflow unavailable)  
**When** `config.tracking.backend: tensorboard` is set  
**Then** metrics are logged to `outputs/{run}/tensorboard/` directory  
**And** CSV fallback also written: `outputs/{run}/metrics.csv`

**Tasks:**
- [ ] Verify P5 key convention in `training/trainer.py` MLflow calls
- [ ] Add `mlflow.log_params(config)` at run start with full config dict flattened
- [ ] Log best checkpoint as MLflow artifact
- [ ] Add `config.tracking.backend: mlflow|tensorboard` option with fallback logic
- [ ] Verify `mlflow ui` shows runs correctly from local `mlruns/` directory
- [ ] Ensure `metrics.csv` is always written regardless of backend

**Estimated Effort:** Small (1 day)

---

### Story 8.3: GitHub Actions CI Pipeline

**As a** researcher,  
**I want** a minimal GitHub Actions CI that runs unit tests on every push to `main`,  
**So that** regressions in dataset loader, metrics, and loss functions are caught automatically.

**Acceptance Criteria:**

**Given** a push to `main` branch  
**When** CI runs `pytest dataset/ utils/ training/losses.py -v`  
**Then** all tests pass on CPU-only runner (ubuntu-latest, Python 3.10)  
**And** CI completes in ≤ 5 minutes  
**And** failing tests block merge

**Given** `tests/test_dataset.py`, `tests/test_metrics.py`, `tests/test_losses.py`  
**When** CI runs  
**Then** no real data files are required (synthetic tensors only)  
**And** no CUDA is required (CPU-only)

**Tasks:**
- [ ] Create `.github/workflows/ci.yml` with `pytest dataset/ utils/ training/losses.py`
- [ ] Use `ubuntu-latest` runner, Python 3.10, install from `requirements.txt`
- [ ] Confirm all test fixtures use synthetic data (no data file dependencies)
- [ ] Add CI badge to `README.md`
- [ ] Verify CI passes within 5 minutes

**Estimated Effort:** Small (< 1 day)

---

## Epic Acceptance (Definition of Done)

- [ ] `configs/phase1_baseline.yaml`, `phase2_multitask.yaml`, `phase3_full.yaml` all validated
- [ ] Each training run writes config copy to output directory before epoch 1
- [ ] MLflow logs all config params + per-epoch metrics with P5 key convention
- [ ] `mlflow ui` shows all runs sortable by key metrics
- [ ] `metrics.csv` always written in output dir regardless of MLflow availability
- [ ] `.github/workflows/ci.yml` runs `pytest` CPU-only on push to `main`
- [ ] CI passes in ≤ 5 minutes with no data file dependencies
- [ ] CI badge visible in `README.md`
