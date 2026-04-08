---
stepsCompleted:
  - step-01-init
  - step-02-context
  - step-03-starter
  - step-04-decisions
  - step-05-patterns
  - step-06-structure
  - step-07-validation
  - step-08-complete
workflowType: architecture
lastStep: 8
status: complete
completedAt: '2026-04-08'
inputDocuments:
  - "_bmad-output/planning-artifacts/prd.md"
  - "_bmad-output/planning-artifacts/product-brief-3D_EIT-reconstruction.md"
  - "_bmad-output/planning-artifacts/product-brief-3D_EIT-reconstruction-distillate.md"
  - "_bmad-output/planning-artifacts/project-context.md"
  - "_bmad-output/planning-artifacts/research-documents.md"
workflowType: 'architecture'
project_name: '3D_EIT-reconstruction'
user_name: 'VietAnhVu'
date: '2026-04-07'
---

# Architecture Decision Document

_This document builds collaboratively through step-by-step discovery. Sections are appended as we work through each architectural decision together._

---

## Project Context Analysis

### Requirements Overview

**Functional Requirements (37 FRs — 8 capability areas):**

| Area | FRs | Architectural Implication |
|---|---|---|
| Data Engineering Pipeline (MATLAB) | FR1–FR6 | Standalone batch subsystem; zero runtime coupling to ML pipeline |
| Dataset Management & Validation | FR7–FR9 | Shared filesystem contract; `dataset_split.json` as immutable state |
| Model Training & Optimization | FR10–FR16 | PyTorch `nn.Module` with pluggable head architecture; phased curriculum requires staged activation mechanism |
| Evaluation & Benchmarking | FR17–FR21 | Evaluation must run with zero training code dependency — weights + testset only |
| Inference & Prediction | FR22–FR24 | Stateless CLI entrypoint; no server needed for research use |
| Visualization & Reporting | FR25–FR28 | Pure I/O; matplotlib/pyvista renders from `.npy` files offline |
| Reproducibility & Publication Readiness | FR29–FR33 | Hard gate: pretrained weights + public testset hosted externally (GitHub release / Zenodo) |
| Experiment Management & Tracking | FR34–FR37 | MLflow as primary; YAML config as experiment identity |

**Non-Functional Requirements — Architectural Drivers:**

| NFR | Impact |
|---|---|
| NFR-P1: single-sample inference ≤ 500ms | Model must not require iterative decoding or ensemble at inference |
| NFR-P4: full training ≤ 8GB VRAM | Gradient checkpointing + FP16 must be **on by default**, not optional |
| NFR-R3: deterministic evaluation (bit-for-bit) | Evaluation must explicitly set all seeds + use `torch.backends.cudnn.deterministic = True` |
| NFR-R4: experiment isolation | Output path = `outputs/{config_stem}_{timestamp}/` — never shared across runs |
| NFR-Rep3: one-command metric reproduction | `evaluate.py` must auto-download weights + testset if not present locally |
| NFR-M2: path independence | Zero hardcoded paths in any script; everything via config or CLI |

**Scale & Complexity Assessment:**

- **Primary domain:** Scientific ML research pipeline (not web, not server)
- **Complexity level:** High — algorithmically novel, dual-system boundary, multi-task optimization tension
- **Dataset scale:** 5,000–10,000 samples × 4 files each = ~40,000 `.npy` files on disk
- **Model complexity:** 3D encoder-decoder with 2 dense heads (+ 1 growth-phase head) — potentially 50M–150M parameters before pruning
- **Estimated architectural components:** 8 (data pipeline, dataset loader, FCN projector, encoder, decoder, heads ×2, training harness)

---

### Technical Constraints & Dependencies

| Constraint | Source | Hard/Soft |
|---|---|---|
| MATLAB R2023b/R2024a + EIDORS v3.12-ng | Data pipeline | Hard — no Python equivalent for grychtol2016a FEM |
| Fixed `adult_male_grychtol2016a_1x32` FEM model (16 electrodes, 208 measurements, adjacent-adjacent) | Reproducibility requirement | Hard — changing model breaks community comparability |
| `.npy` interface: `sample_XXXXX/` folders with `voltage_208.npy [208,float32]`, `lung_mask_64.npy [64,64,64,uint8]`, `injury_mask_64.npy [64,64,64,uint8]`, `severity_label.txt` | Cross-pipeline contract | Hard — file format defines the decoupling boundary |
| PyTorch 2.0.1 + CUDA 11.8 (dev); upgrade path to 2.1+/12.1 documented | NFR-M3 | Soft — upgradeable with documented steps |
| 4GB VRAM (RTX 3050) for development; cloud GPU for full training | NFR-P4 | Hard constraint for local debug; full training moves to cloud |
| Stratified 80/10/10 split fixed in `dataset_split.json` before any training | NFR-R3, FR7 | Hard — split file is committed, never regenerated |
| MIT License for all code and derived data | Domain requirement | Hard |

---

### Cross-Cutting Concerns Identified

1. **Reproducibility as architecture-level concern** — Affects: random seed handling (PyTorch + NumPy + Python `random`), config schema design, evaluation CLI contract, dataset split immutability, output directory isolation.

2. **Multi-task loss balance** — Uncertainty-weighted loss (Kendall et al.) requires learnable `log_var` parameters per task. These are part of the model graph, not training config. Must be versioned with model checkpoints.

3. **Phased head activation curriculum** — Training loop must support staged head activation (reconstruction → segmentation → severity classification): freeze/unfreeze specific heads, per-head loss masking, per-head metric logging.

4. **MATLAB↔Python decoupling boundary** — The `.npy` interface is the only contract. MATLAB scripts must never be imported or called from Python. Python scripts must never depend on MATLAB `.mat` files being present.

5. **Cloud portability** — All path references via config/CLI; no `os.getcwd()` assumptions. Google Drive / Kaggle `/kaggle/input/` mount points must work without code changes.

6. **Paper artifact immutability** — Pretrained weights + public testset once published must never change (versioned GitHub release / Zenodo DOI). `evaluate.py` must auto-download by version tag, not `latest`.

---

## Starter Template Evaluation

### Primary Technology Domain

Scientific ML Research Pipeline — Python/PyTorch CLI-driven scripts (no web server, no UI framework). Traditional web/app starter templates do not apply.

### Starter Options Considered

| Option | Rationale | Decision |
|---|---|---|
| `cookiecutter-data-science` v2 (DrivenData) | Standard ML research scaffold; widely cited in papers | **Rejected** — directory structure conflicts with PRD-defined entrypoints; requires heavy adaptation |
| PyTorch Lightning project template | Good for large training pipelines with callbacks | **Rejected** — adds framework dependency not in PRD; overkill for single-researcher project |
| **Custom Python scaffold** | Directly implements PRD-defined structure; no migration cost | **Selected** |

### Selected Approach: Custom Python Project Scaffold

**Rationale:** The PRD (FR10–FR37, NFR-M2, NFR-Rep4) fully specifies the project structure, entrypoints, config pattern, and module boundaries. Any generic starter would require more refactoring than building directly from spec.

**Initialization Command:**
```bash
# No CLI starter — scaffold created directly per PRD spec
# See directory structure below
```

**Architectural Decisions Established by Scaffold:**

**Language & Runtime:**
- Python 3.10 (primary), 3.11 (supported)
- Flat scripts at project root for direct `python train.py` invocation
- Internal modules in `model/`, `dataset/`, `training/`, `utils/` as importable packages

**Configuration System:**
- PyYAML (raw YAML, no Hydra/OmegaConf) — sufficient for single-researcher project, zero additional dependency
- One YAML file per experiment in `configs/`; schema documented in `docs/config-reference.md`
- CLI entrypoints accept `--config <path>` as sole required argument

**Experiment Tracking:**
- MLflow (primary): auto-generates `mlruns/` directory; no server required for local use
- Fallback: TensorBoard + CSV log (zero-dependency alternative)

**Testing Infrastructure:**
- `pytest` for unit tests on dataset loader and metric functions

**Code Organization:**
```
3D_EIT-reconstruction/
├── train.py                   # Entry: python train.py --config configs/exp_001.yaml
├── evaluate.py                # Entry: python evaluate.py --model pretrained --testset public
├── inference.py               # Entry: python inference.py --input voltage_208.npy
├── visualize.py               # Entry: python visualize.py --sample sample_00001
├── configs/
│   └── experiment_001.yaml    # Canonical experiment config
├── dataset/
│   ├── __init__.py
│   ├── eit_dataset.py         # EITDataset PyTorch loader
│   └── validate_setup.py      # Entry: python dataset/validate_setup.py --samples 5
├── model/
│   ├── __init__.py
│   ├── encoder.py             # U²-CPML encoder (nested RSU blocks + dilated convolutions)
│   ├── decoder.py             # RAU-Net3D decoder
│   ├── heads.py               # Reconstruction, Segmentation, Classification heads
│   └── diag_u2_ra_net.py      # Assembled Diag-U²-RA-Hybrid-Net
├── training/
│   ├── __init__.py
│   ├── trainer.py             # Training loop with phased curriculum support
│   └── losses.py              # Uncertainty-weighted multi-task loss
├── utils/
│   ├── __init__.py
│   ├── metrics.py             # SSIM, RCVE, Dice, Hausdorff
│   ├── reproducibility.py     # Seed setting, determinism flags
│   └── checkpointing.py       # Save/resume checkpoint logic
├── matlab/
│   ├── preprocess_lung.m
│   ├── Grychtol2016.m
│   └── mat2npy.m              # Conversion script: .mat → .npy
├── docs/
│   ├── config-reference.md
│   ├── matlab_setup.md
│   └── setup-troubleshooting.md
├── requirements.txt           # Pinned Python dependencies
├── environment.yml            # Conda environment export
└── README.md
```

**Development Experience:**
- All random seeds via `utils/reproducibility.py::set_all_seeds(seed)` called once at process start
- Output isolation: `outputs/{config_stem}_{timestamp}/` per experiment run
- No hardcoded paths — all resolved from YAML config or CLI arguments

---

## Core Architectural Decisions

### Decision Priority Analysis

**Critical Decisions (Block Implementation):**
- Multi-task loss weighting method (D2.1) — directly impacts top project risk (loss divergence)
- Model output format (D3.1) — contracts between all modules
- Split strategy (D1.3) — required before any training run

**Important Decisions (Shape Architecture):**
- Training curriculum trigger (D2.2)
- LR scheduler (D4.2)
- Voltage normalization scope (D1.1)
- Data augmentation policy (D1.2)

**Deferred Decisions (Post-MVP):**
- Weight distribution platform (D5.1) — needed only at paper submission
- CI/CD setup (D5.2) — nice-to-have, not blocking
- 3D severity visualization (PRD Growth phase)

---

### Data Architecture

**D1.1 — Voltage Normalization: Online (in `__getitem__`)**
- Decision: Normalize voltages inside the dataset loader, not as a preprocessing step
- Rationale: 208 float32 values per sample → overhead negligible; eliminates derived-data management
- Affects: `dataset/eit_dataset.py`

**D1.2 — Data Augmentation: Configurable Gaussian Noise on Voltage**
- Decision: Gaussian noise injection on voltage with σ configurable in YAML; supports `augmentation: none` to disable
- Config schema:
  ```yaml
  augmentation:
    voltage_noise_sigma: 0.003   # set to 0.0 or omit for baseline/debug
  ```
- Rationale: Physically motivated (electrode contact noise); inline config flag allows clean ablation and debug baseline without code changes
- Affects: `dataset/eit_dataset.py`

**D1.3 — Split Strategy: Fixed CSV Manifest**
- Decision: `splits/train.csv`, `splits/val.csv`, `splits/test.csv` — fixed once, version-controlled
- Rationale: Exact reproducibility required for paper; standard in medical imaging; auditable under Git
- Additional directory: `splits/` added to scaffold (not in Step 3 listing — correction noted)
- Affects: `dataset/eit_dataset.py`, `dataset/validate_setup.py`

---

### Multi-Task Loss Architecture

**D2.1 — Loss Weighting: Learnable Uncertainty Weights (Kendall et al. 2018)**
- Decision: Homoscedastic uncertainty weighting — learnable log-variance parameters σ₁, σ₂, σ₃
- Formula: $\mathcal{L}_{total} = \sum_i \frac{1}{2\sigma_i^2} \mathcal{L}_i + \log \sigma_i$
- Implementation: `log_sigma` params exposed to optimizer; saved/restored in checkpoints
- Rationale: Multi-task loss convergence = top project risk (PRD Step 8 scoping); auto-balance avoids manual λ tuning across 3 heads
- Affects: `training/losses.py`, `utils/checkpointing.py`

**D2.2 — Training Curriculum: Manual Config Flag**
- Decision: `phase: 1 | 2 | 3` in experiment YAML controls which heads are active
  - Phase 1: Reconstruction head only
  - Phase 2: Reconstruction + Segmentation
  - Phase 3: All heads (MVP complete)
- Rationale: Transparent, safe to resume from checkpoint at any phase; no implicit metric threshold required
- Affects: `training/trainer.py`, `configs/`

---

### Model Interface

**D3.1 — Model Output Format: `dict`**
- Decision: `forward()` returns `dict` — `{"recon": Tensor, "seg_logit": Tensor, "cls_logit": Tensor}`
- Phase 1/2 outputs: only active keys populated; inactive keys absent (not `None`)
- Rationale: Self-documenting; safe extension when adding Growth-phase head; avoids positional fragility of tuples
- Affects: `model/diag_u2_ra_net.py`, `training/trainer.py`, `training/losses.py`, `utils/metrics.py`

---

### Training Infrastructure

**D4.1 — Cloud GPU Platform**
- Primary: **Google Colab Pro** (T4/A100) — stable environment, Jupyter-native, cost-effective for thesis budget
- Fallback: **Kaggle** (free T4×2, 30h/week limit) — zero cost for ablation experiments
- Final training run: Vast.ai A100 (~$0.3–0.5/h) if Colab quota insufficient
- Note: All scripts must run identically local (RTX 3050 4GB, FP16+grad-checkpoint) and cloud without path changes

**D4.2 — LR Scheduler: Linear Warmup + CosineAnnealingLR**
- Decision: 5-epoch linear warmup → Cosine decay to η_min=1e-6
- Implementation: `torch.optim.lr_scheduler.SequentialLR` wrapping `LinearLR` + `CosineAnnealingLR`
- Rationale: Prevents early instability from random init on 3D conv stack; smooth decay standard in medical imaging DL
- Affects: `training/trainer.py`

---

### Artifacts & Reproducibility Infrastructure

**D5.1 — Model Weight Distribution**
- Decision: GitHub Release (primary, auto-download by `evaluate.py --model-version vX.Y.Z`) + Zenodo DOI mirror
- GitHub Release: binary ≤ 2GB/release, same repository, simple URL scheme
- Zenodo: persistent academic DOI, immutable content → satisfies PRD paper artifact immutability requirement
- `evaluate.py` CLI: `--model-version v1.0.0` triggers auto-download; `--weights /path/to/local.pth` for local override
- Affects: `evaluate.py`

**D5.2 — CI/CD: Minimal GitHub Actions**
- Decision: Single workflow `ci.yml` — triggers on push to `main`
- Scope: `pytest dataset/ utils/ training/losses.py` — unit tests only (no GPU required)
- Rationale: Catches data loader and metric regressions; avoids over-engineering for single-researcher project
- Affects: `.github/workflows/ci.yml` (new file at paper submission stage)

---

### Decision Impact Analysis

**Implementation Sequence (dependencies-first):**
1. `splits/` manifest → `dataset/eit_dataset.py` (D1.3 before D1.1/D1.2 usable)
2. `model/diag_u2_ra_net.py` dict interface (D3.1 before trainer/losses)
3. `training/losses.py` uncertainty weighting + `log_sigma` (D2.1)
4. `training/trainer.py` phase flag + scheduler (D2.2, D4.2)
5. `utils/checkpointing.py` save/restore `log_sigma` (D2.1 dependency)
6. `dataset/eit_dataset.py` noise augmentation + normalization (D1.1, D1.2)
7. `evaluate.py` version download logic (D5.1 — last, pre-submission)

**Cross-Component Dependencies:**
- D2.1 uncertainty weights → D3.1 dict output (losses.py iterates dict keys to apply σ per head)
- D1.3 CSV manifest → D4.1 cloud GPU (same splits file used on all platforms via mounted Drive/Kaggle dataset)
- D2.2 phase config → D3.1 dict output (trainer gates dict keys by active phase)

---

## Implementation Patterns & Consistency Rules

### Pattern Categories Defined

**Critical Conflict Points Identified:** 9 areas where AI agents could make different choices without explicit rules.

---

### Naming Patterns

**P1 — Python Naming Conventions**

| Object | Pattern | Example |
|---|---|---|
| Module / file | `snake_case.py` | `eit_dataset.py`, `val_metrics.py` |
| Class | `PascalCase` | `EITDataset`, `DiagU2RANet`, `MultiTaskLoss` |
| Function / method | `snake_case` | `forward()`, `set_all_seeds()` |
| Variable | `snake_case` | `batch_size`, `log_sigma` |
| Constant (Python) | `UPPER_SNAKE` | `MAX_EPOCHS` |
| Config key (YAML) | `snake_case` | `max_epochs:` |
| Private helper | `_snake_case` | `_validate_split()` |

---

### Structure Patterns

**P2 — Tensor Shape Documentation**

Every function that receives or returns a `Tensor` **must** comment shapes at the definition site:

```python
# CORRECT
def forward(self, x: torch.Tensor) -> dict:
    # x: [B, 208]  float32
    # returns: {"recon": [B, 64, 64, 64], "seg_logit": [B, 1, 64, 64, 64]}

# WRONG — shapes undocumented
def forward(self, x):
    ...
```

**P9 — Test Organization**

```
tests/
├── test_dataset.py        # EITDataset: shape, dtype, split loading
├── test_losses.py         # MultiTaskLoss: output keys, sigma gradient
├── test_metrics.py        # SSIM, RCVE, Dice: known-answer unit tests
└── test_model_forward.py  # DiagU2RANet: forward pass shape check (CPU, small B)
```

- Tests run **CPU-only** (no GPU required for CI)
- Fixtures use synthetic random tensors (no real data files needed)
- Test function naming: `test_<what>_<condition>()`

---

### Format Patterns

**P3 — Config YAML Schema (mandatory top-level keys)**

```yaml
seed: 42
phase: 1              # 1 | 2 | 3
data:
  dataset_root: ""
  splits_dir: "splits/"
  augmentation:
    voltage_noise_sigma: 0.003   # 0.0 to disable for debug/baseline
model:
  encoder: "u2_cpml"
  decoder: "rau_net3d"
training:
  epochs: 100
  batch_size: 2
  lr: 1.0e-4
  scheduler: "warmup_cosine"
  warmup_epochs: 5
output_dir: "outputs/"
```

**P4 — Model Output Dict Keys (immutable contract)**

| Phase active | Keys present in output dict |
|---|---|
| 1 | `"recon"` only |
| 2 | `"recon"`, `"seg_logit"` |
| 3 | `"recon"`, `"seg_logit"`, `"cls_logit"` |

Downstream code checks `if "seg_logit" in outputs:` — never index by position.

**P7 — Checkpoint Format**

```python
{
    "epoch": int,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "log_sigma": loss_fn.log_sigma.data,   # D2.1 uncertainty params
    "config": dict,                         # full config dict
    "val_metrics": dict,                    # latest val metrics snapshot
}
```

Resume: `checkpointing.load_checkpoint(model, optimizer, scheduler, loss_fn, path)`.

---

### Communication Patterns

**P5 — MLflow Metric Key Convention**

All keys: `{split}_{metric}_{head}` — lowercase snake_case, no abbreviations:

```python
# CORRECT
mlflow.log_metric("train_loss_total", ...)
mlflow.log_metric("val_ssim_recon", ...)
mlflow.log_metric("val_dice_seg", ...)
mlflow.log_metric("val_rcve_recon", ...)

# WRONG
mlflow.log_metric("trainLoss", ...)
mlflow.log_metric("SSIM", ...)
```

**P6 — Logging vs Print**

| Situation | Use |
|---|---|
| Temporary debug output | `print()` — delete before commit |
| Training epoch/batch progress | `print()` or `tqdm` (stdout expected) |
| Data integrity warnings | `warnings.warn()` |
| Module-level runtime info | `logging.getLogger(__name__)` |
| Errors with context | `raise ValueError(f"...: {path}")` |

---

### Process Patterns

**P8 — Error Handling in Dataset Loader (fail-fast)**

```python
# CORRECT — explicit, includes path in message
sample_path = self.root / sample_id / "voltage_208.npy"
if not sample_path.exists():
    raise FileNotFoundError(f"Missing voltage file: {sample_path}")

# WRONG — silent skip hides data issues
if not sample_path.exists():
    return None
```

---

### Enforcement Guidelines

**All AI Agents MUST:**
- Comment tensor shapes on all `forward()` and data transform functions (P2)
- Match model output dict keys exactly per P4 contract — no positional indexing
- Log MLflow metrics with `train_` / `val_` prefix + full snake_case key (P5)
- Save checkpoints with complete schema from P7 (resume compatibility)
- Raise `FileNotFoundError` / `ValueError` with path context in dataset code (P8)
- Use mandatory YAML top-level keys from P3 in all new experiment configs

**Pattern Anti-Examples:**
- `model(x)[0]` — fragile positional output (violates P4)
- `mlflow.log_metric("SSIM", v)` — ambiguous key (violates P5)
- Returning `None` from `__getitem__` on missing file (violates P8)
- Checkpoint without `log_sigma` (breaks uncertainty weight resume, violates P7)

---

## Project Structure & Boundaries

### Complete Project Directory Structure

```
3D_EIT-reconstruction/
├── train.py                          # python train.py --config configs/phase1_baseline.yaml
├── evaluate.py                       # python evaluate.py --model-version v1.0.0
├── inference.py                      # python inference.py --input path/to/voltage_208.npy
├── visualize.py                      # python visualize.py --sample sample_00001
│
├── configs/
│   ├── phase1_baseline.yaml          # Reconstruction head only (phase: 1)
│   ├── phase2_multitask.yaml         # + Segmentation head (phase: 2)
│   └── phase3_full.yaml              # All 3 heads (phase: 3, MVP-complete)
│
├── splits/                           # Fixed CSV manifests — version-controlled, never regenerated
│   ├── train.csv                     # col: sample_id
│   ├── val.csv
│   └── test.csv                      # Held-out; touched only for final evaluation
│
├── dataset/
│   ├── __init__.py
│   ├── eit_dataset.py                # EITDataset: loads splits CSV, reads .npy files, online normalize + augment
│   └── validate_setup.py             # Sanity check: file existence, shapes, dtype
│
├── model/
│   ├── __init__.py
│   ├── encoder.py                    # U²-CPML encoder: nested RSU blocks + dilated convolutions, in [B,208]
│   ├── decoder.py                    # RAU-Net3D decoder: 3D depthwise conv + recurrent attention, in feature maps
│   ├── heads.py                      # ReconHead [B,64³], SegHead [B,1,64³], ClsHead [B,4]
│   └── diag_u2_ra_net.py             # Assembled model: returns dict per P4 contract
│
├── training/
│   ├── __init__.py
│   ├── trainer.py                    # Training loop: phase gating, warmup+cosine scheduler, MLflow logging
│   └── losses.py                     # MultiTaskLoss: uncertainty-weighted σ₁σ₂σ₃, exposes log_sigma params
│
├── utils/
│   ├── __init__.py
│   ├── metrics.py                    # SSIM, RCVE, Dice (volumetric), Hausdorff95
│   ├── reproducibility.py            # set_all_seeds(seed): torch, numpy, random, cudnn.deterministic
│   └── checkpointing.py              # save/load_checkpoint with full P7 schema
│
├── matlab/
│   ├── preprocess_lung.m             # LIDC-IDRI → 64³ binary mask
│   ├── Grychtol2016.m                # FEM mesh: adult_male_grychtol2016a_1x32, 16 electrodes
│   └── mat2npy.m                     # EIDORS solve output → voltage_208.npy + masks + label
│
├── tests/
│   ├── test_dataset.py               # EITDataset: shape [B,208], dtype float32, split sizes
│   ├── test_losses.py                # MultiTaskLoss: keys, log_sigma has grad, phase-1 skip
│   ├── test_metrics.py               # SSIM/RCVE/Dice: known-answer unit tests on synthetic volumes
│   └── test_model_forward.py         # DiagU2RANet CPU: dict output keys, tensor shapes per phase
│
├── docs/
│   ├── config-reference.md           # Full YAML schema documentation
│   ├── matlab_setup.md               # EIDORS install, Grychtol mesh, mat2npy usage
│   └── setup-troubleshooting.md      # Common env issues (CUDA, MATLAB path, npy dtype)
│
├── outputs/                          # gitignored — created per run: outputs/{config_stem}_{timestamp}/
│   └── .gitkeep
├── mlruns/                           # gitignored — MLflow auto-generated
│   └── .gitkeep
│
├── .github/
│   └── workflows/
│       └── ci.yml                    # pytest dataset/ utils/ training/losses.py — CPU-only
│
├── requirements.txt                  # Pinned: torch, numpy, scikit-image, mlflow, pyyaml, pytest
├── environment.yml                   # Conda: python=3.10 + requirements
├── .gitignore                        # outputs/ mlruns/ __pycache__/ *.pth data/
└── README.md
```

---

### Architectural Boundaries

**B1 — MATLAB ↔ Python Boundary** (`matlab/` → file system → `dataset/`)
- Interface: `sample_XXXXX/` folders — `voltage_208.npy [208,float32]`, `lung_mask_64.npy [64³,uint8]`, `injury_mask_64.npy [64³,uint8]`, `severity_label.txt`
- Rule: Python code never imports MATLAB; MATLAB code never imports Python
- Coordinate mapping (`ix = round(x+180)`, `iy = round(y+180)`, `iz = round(z-20)`) lives in `mat2npy.m` only

**B2 — Dataset ↔ Model Boundary** (`dataset/` → `model/`)
- Interface: `DataLoader` batches — `(voltage [B,208], recon_target [B,64³], seg_target [B,1,64³], cls_target [B])`
- Normalization and augmentation happen entirely inside `eit_dataset.py` — model receives clean normalized tensors

**B3 — Model ↔ Training Boundary** (`model/` → `training/`)
- Interface: `dict` output per P4 contract — `{"recon": T, "seg_logit": T, "cls_logit": T}`
- `losses.py` and `metrics.py` consume keys by name only — never positional

**B4 — Training ↔ Utils Boundary** (`training/` → `utils/`)
- `trainer.py` calls `metrics.py` functions at validation time
- `trainer.py` calls `checkpointing.save_checkpoint()` after each epoch; `loss_fn.log_sigma` exposed directly to checkpoint schema

**B5 — Local ↔ Cloud Boundary** (all platforms)
- Only `data.dataset_root` in YAML config differs between environments
- `splits/` CSV, `configs/` YAML are identical across local and cloud (committed to Git)

---

### Requirements to Structure Mapping

| FR Group | Description | Primary Location |
|---|---|---|
| FR1–FR4 | FEM simulation, EIDORS mesh, voltage generation | `matlab/Grychtol2016.m`, `matlab/mat2npy.m` |
| FR5–FR7 | Sample folder format, dtype, shape contract | `dataset/eit_dataset.py`, `dataset/validate_setup.py` |
| FR8 | Train/val/test split | `splits/*.csv` |
| FR9 | LIDC-IDRI lung mask preprocessing | `matlab/preprocess_lung.m` |
| FR10–FR13 | U²-CPML encoder | `model/encoder.py` |
| FR14–FR15 | RAU-Net3D decoder | `model/decoder.py` |
| FR16 | Assembled Diag-U²-RA-Hybrid-Net | `model/diag_u2_ra_net.py`, `model/heads.py` |
| FR17–FR20 | Training loop, phase gating, gradient checkpointing | `training/trainer.py` |
| FR21–FR22 | Uncertainty-weighted multi-task loss | `training/losses.py` |
| FR23 | LR scheduler (warmup + cosine) | `training/trainer.py` |
| FR24–FR27 | SSIM, RCVE, Dice, Hausdorff evaluation | `utils/metrics.py`, `evaluate.py` |
| FR28–FR30 | 2D slice visualization (axial/sagittal/coronal) | `visualize.py` |
| FR31–FR33 | Seed setting, determinism, checkpoint resume | `utils/reproducibility.py`, `utils/checkpointing.py` |
| FR34–FR35 | YAML config system, CLI `--config` | `configs/`, all entrypoints |
| FR36–FR37 | Pretrained weights distribution, public test set | `evaluate.py` (auto-download), GitHub Release + Zenodo |

---

### Integration Points & Data Flow

```
[MATLAB EIDORS simulation]
        │ mat2npy.m
        ▼
[data/{sample_XXXXX}/]  ── splits/train.csv ──►  EITDataset.__getitem__()
                                                          │ online normalize + noise aug
                                                          ▼
                                                  DataLoader [B, 208]
                                                          │
                                                          ▼
                                              DiagU2RANet.forward(x)
                                                          │
                                              {"recon":T, "seg_logit":T, "cls_logit":T}
                                              ┌───────────┴───────────┐
                                              ▼                       ▼
                                      MultiTaskLoss              metrics.py
                                      (uncertainty σ)            SSIM/Dice/RCVE
                                              │                       │
                                              ▼                       ▼
                                       scalar loss              MLflow log_metric
                                              │                  (val_ssim_recon…)
                                              ▼
                                    optimizer.step()
                                              │
                                    checkpointing.save()
                                              │
                               outputs/{config_stem}_{timestamp}/
                                    ├── checkpoint_best.pth
                                    ├── config.yaml  (copy)
                                    └── metrics.csv
```

---

## Architecture Validation Results

### Coherence Validation ✅

**Decision Compatibility:**

| Decision Pair | Compatible | Note |
|---|---|---|
| PyYAML + `phase: 1\|2\|3` flag | ✅ | Direct YAML key, no Hydra dependency |
| Uncertainty weights (D2.1) + dict output (D3.1) | ✅ | `losses.py` iterates `outputs.keys()` to map σ per head |
| Warmup+Cosine (D4.2) + `SequentialLR` | ✅ | Built-in PyTorch, no extra dependencies |
| MLflow local mode + Kaggle/Colab cloud | ✅ | `mlruns/` in working dir; no server required |
| FP16 + gradient checkpointing | ✅ | Both flags in `trainer.py`; standard pattern |
| CSV manifests + cloud environment | ✅ | B5 boundary: only `data.dataset_root` changes |

**Pattern Consistency:** All patterns P1–P9 are consistent with the selected stack. No naming conflicts with any library.

**Structure Alignment:** PASS — `splits/` directory added to structure (correction from Step 3 scaffold).

---

### Requirements Coverage Validation ✅

**Functional Requirements (37 FRs):** All 37 FRs mapped to specific files in the Step 6 Requirements-to-Structure table. No FR without a file location.

**Non-Functional Requirements (17 NFRs):**

| NFR Category | Coverage |
|---|---|
| Performance (NFR-P1–P5) | FP16 + gradient checkpointing in `trainer.py`; `batch_size` in YAML |
| Reliability (NFR-R1–R4) | Fixed CSV splits, `set_all_seeds()`, checkpoint resume, output isolation |
| Reproducibility (NFR-Rep1–Rep4) | `reproducibility.py`, immutable splits, `config.yaml` copy per run |
| Maintainability (NFR-M1–M4) | Flat structure, PyYAML (no Hydra), tensor shape comments (P2), pytest CI |
| Portability (NFR-Port1–Port2) | `environment.yml` + `requirements.txt`; single config key change for cloud |

---

### Implementation Readiness Validation ✅

**Decision Completeness:** All 11 decisions (D1.1–D5.2) have rationale, `affects:` list, and implementation notes.

**Structure Completeness:** Full tree with 34 named files/directories. Every entrypoint, module, and test file explicitly named.

**Pattern Completeness:** 9 patterns (P1–P9) cover naming, tensor shape comments, YAML schema, model output contract, MLflow keys, logging, checkpoint format, error handling, and test organization.

---

### Gap Analysis Results

**Critical Gaps:** None.

**Important Gaps (non-blocking, address during implementation):**

| Gap | Priority | Resolution path |
|---|---|---|
| `inference.py` input/output contract not fully detailed | Medium | Specify in implementation story: `voltage_208.npy` → output dict → save JSON/npy |
| Severity label encoding (0–3 int vs one-hot) | Medium | Document `cls_target [B]` as integer class label in `eit_dataset.py` docstring |
| YAML schema validation at runtime | Low | `validate_setup.py` can extend to check required keys vs P3 schema |

**Nice-to-Have (deferred):** `mypy` type checking, pre-commit lint hooks (black + flake8).

---

### Architecture Completeness Checklist

**✅ Requirements Analysis**
- [x] Project context thoroughly analyzed (Step 2)
- [x] Scale and complexity assessed (single-researcher, RTX 3050 4GB constraint)
- [x] Technical constraints identified (FP16, grad checkpoint, adjacent-adjacent FEM, 208 measurements)
- [x] Cross-cutting concerns mapped (reproducibility, paper artifact immutability)

**✅ Architectural Decisions**
- [x] 11 decisions documented with rationale and `affects:` list
- [x] Technology stack fully specified (Python 3.10, PyTorch, PyYAML, MLflow, pytest)
- [x] Component boundaries defined (B1–B5)
- [x] Performance considerations addressed (FP16, gradient checkpointing, warmup+cosine)

**✅ Implementation Patterns**
- [x] Naming conventions — 7-rule table (P1)
- [x] Tensor shape documentation with examples (P2)
- [x] YAML config schema with mandatory keys (P3)
- [x] Model output dict contract per phase (P4)
- [x] MLflow key convention (P5), logging (P6), checkpoint (P7), error handling (P8), test organization (P9)

**✅ Project Structure**
- [x] Complete directory tree — 34 items, all named
- [x] Boundaries B1–B5 documented
- [x] Data flow diagram included
- [x] FR→file mapping table complete (37 FRs)

---

### Architecture Readiness Assessment

**Overall Status: READY FOR IMPLEMENTATION ✅**

**Confidence Level: High** — no ambiguous decision points remaining; all implementation-blocking questions resolved.

**Key Strengths:**
- Top project risk (multi-task loss divergence) directly addressed with learnable uncertainty weighting (D2.1)
- Paper reproducibility requirements have concrete mechanisms: fixed splits, seed utils, config copy per run, immutable release artifacts
- Cloud/local portability via single `data.dataset_root` config key change (B5)
- Model output dict contract (P4) prevents the most common ML codebase fragility (positional indexing)
- Phase-gating via `phase: 1|2|3` config flag enables incremental validation of each head

**Areas for Future Enhancement (Growth phase):**
- 3D volumetric visualization (deferred by PRD scoping decision)
- `mypy` type annotations across codebase
- Pre-commit lint hooks (black + flake8)
- Hyperparameter search integration (Optuna or Ax)

### Implementation Handoff

**AI Agent Guidelines:**
- Follow all architectural decisions exactly as documented (D1.1–D5.2)
- Use implementation patterns consistently across all components (P1–P9)
- Respect project structure and boundaries (B1–B5)
- Refer to this document for all architectural questions before making independent decisions

**First Implementation Priority:**
1. Create `splits/` CSV manifests from available sample IDs
2. Implement `dataset/eit_dataset.py` and verify with `dataset/validate_setup.py`
3. Implement `model/` stack bottom-up: `encoder.py` → `decoder.py` → `heads.py` → `diag_u2_ra_net.py`
4. Implement `training/losses.py` with uncertainty weights
5. Implement `training/trainer.py` with phase gating and scheduler
6. Wire `train.py` entrypoint and run Phase 1 smoke test
