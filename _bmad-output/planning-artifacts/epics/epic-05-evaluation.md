# Epic 5: Evaluation & Benchmarking

**Status:** Not Started  
**Phase:** MVP  
**FRs Covered:** FR17, FR18, FR19, FR20, FR21  
**NFRs Covered:** NFR-P1, NFR-P5, NFR-Rep3  
**Dependencies:** Epic 3 (model), Epic 4 (checkpointing, metrics), Epic 7 (pretrained weights on GitHub)

---

## Epic Goal

Implement the complete evaluation pipeline: metric computation (SSIM, RCVE, Dice, Hausdorff), pretrained weight auto-download, baseline benchmarking, ablation study execution, and the one-command reviewer verification entrypoint `python evaluate.py --model pretrained --testset public`.

---

## Stories

### Story 5.1: Evaluation Metrics Implementation

**As a** researcher,  
**I want** to implement all four evaluation metrics as standalone, tested functions,  
**So that** metrics are reproducible across evaluation runs and implementations can be independently verified.

**Acceptance Criteria:**

**Given** a predicted volume `pred [B,64,64,64]` and ground truth `gt [B,64,64,64]`  
**When** `metrics.ssim_3d(pred, gt)` is called  
**Then** returns SSIM value in range [0, 1] computed over 3D volumes  
**And** identical inputs return SSIM = 1.0

**Given** `pred` and `gt` volumes  
**When** `metrics.rcve(pred, gt)` is called  
**Then** returns RCVE (Relative Contrast to Variation Error) = ‖pred−gt‖₂/‖gt‖₂

**Given** predicted logits `seg_logit [B,1,64,64,64]` and binary target `seg_target [B,1,64,64,64]`  
**When** `metrics.dice_score(seg_logit, seg_target, threshold=0.5)` is called  
**Then** returns volumetric Dice coefficient in range [0, 1]

**When** `metrics.hausdorff95(seg_logit, seg_target)` is called  
**Then** returns 95th percentile Hausdorff distance in voxels

**Tasks:**
- [ ] Implement `utils/metrics.py`: `ssim_3d`, `rcve`, `dice_score`, `hausdorff95`
- [ ] Add tensor shape comments per P2 on all functions
- [ ] Unit tests in `tests/test_metrics.py`: known-answer tests (identical inputs, zero inputs, all-ones)
- [ ] Verify all metrics run on CPU (no CUDA required for evaluation scripts)

**Estimated Effort:** Medium (2–3 days)

---

### Story 5.2: `evaluate.py` Entrypoint with Pretrained Weight Auto-Download

**As a** supervisor / external reviewer,  
**I want** to reproduce all paper metrics with a single command,  
**So that** I can verify reported results without access to training data or code.

**Acceptance Criteria:**

**Given** `python evaluate.py --model pretrained --testset public`  
**When** run on a machine with internet access and CUDA GPU (≥ RTX-class)  
**Then** pretrained weights are auto-downloaded from GitHub Release (version tag from config)  
**And** public test set is loaded from local path specified in config  
**And** full metrics report is printed: SSIM, RCVE, Dice, Hausdorff per sample + mean ± std  
**And** report is saved to `outputs/eval_{model_version}_{timestamp}/metrics_report.csv`  
**And** total runtime ≤ 10 minutes on 1000-sample test set (NFR-P5)

**Given** `--model /path/to/local.pth` flag  
**When** run  
**Then** local weights are used instead of downloading

**Given** pretrained weights already downloaded  
**When** command is re-run  
**Then** download is skipped (cache check by filename + size)

**Given** a single sample (B=1)  
**When** inference runs  
**Then** total time (load + forward) ≤ 500ms (NFR-P1)

**Tasks:**
- [ ] Implement `evaluate.py` with `argparse`: `--model`, `--testset`, `--model-version`, `--output-dir`
- [ ] Implement GitHub Release auto-download with version tag, cache check
- [ ] Load model from checkpoint, set to eval mode, disable gradients
- [ ] Compute all 4 metrics per sample, aggregate mean ± std
- [ ] Save `metrics_report.csv` with columns: `sample_id, ssim, rcve, dice, hausdorff`
- [ ] Print summary table to stdout
- [ ] Benchmark single-sample inference time and print at end

**Estimated Effort:** Medium (3–4 days)

---

### Story 5.3: Baseline Benchmarking

**As a** researcher,  
**I want** to benchmark my model against established baselines on the same held-out test set,  
**So that** paper results are directly comparable to prior work.

**Acceptance Criteria:**

**Given** the public held-out test set  
**When** `python evaluate.py --model baseline --baseline u2_cpml` is run  
**Then** U²-CPML-Net single-task reconstruction baseline is evaluated using same metrics  
**And** results are saved to `outputs/eval_baseline_u2cpml_{timestamp}/metrics_report.csv`

**Given** baselines: U²-CPML-Net (recon only), RAU-Net3D (seg only), NOSER, GREIT  
**When** all baselines are evaluated  
**Then** a comparison table is produced: model × metric grid

**Tasks:**
- [ ] Implement single-task U²-CPML-Net reconstruction baseline (encoder + recon head only)
- [ ] Implement NOSER and GREIT baselines as standalone evaluation functions (or wrappers if MATLAB)
- [ ] Add `--baseline` flag to `evaluate.py`
- [ ] Generate `outputs/comparison_table.csv` with all models × metrics

**Estimated Effort:** Medium (3–5 days)

---

### Story 5.4: Ablation Study Runner

**As a** researcher,  
**I want** to run ablation studies comparing single-task vs multi-task variants automatically,  
**So that** I can demonstrate the contribution of each component in the paper.

**Acceptance Criteria:**

**Given** three trained model checkpoints: single-task recon, single-task seg, 2-head multi-task  
**When** ablation study is run  
**Then** all three are evaluated on the same test set with the same metrics  
**And** results table shows improvement from multi-task over single-task baselines

**Given** `python evaluate.py --ablation --config configs/ablation.yaml`  
**When** run  
**Then** ablation config lists all checkpoints and labels  
**And** a single `ablation_results.csv` is produced

**Tasks:**
- [ ] Define `configs/ablation.yaml` schema listing checkpoint paths and display names
- [ ] Add `--ablation` flag to `evaluate.py` that iterates checkpoints from config
- [ ] Produce consolidated `ablation_results.csv` with all variants × metrics

**Estimated Effort:** Small (1–2 days)

---

## Epic Acceptance (Definition of Done)

- [ ] All 4 metrics (SSIM, RCVE, Dice, Hausdorff) pass known-answer unit tests
- [ ] `python evaluate.py --model pretrained --testset public` runs end-to-end and produces `metrics_report.csv`
- [ ] Single-sample inference time ≤ 500ms on CUDA GPU (NFR-P1)
- [ ] Full 1000-sample evaluation completes ≤ 10 minutes (NFR-P5)
- [ ] Metrics in `metrics_report.csv` match metrics reported in paper (NFR-Rep3)
- [ ] Baseline benchmarking produces comparison table with at least NOSER and U²-CPML-Net
- [ ] `tests/test_metrics.py` passes CPU-only
