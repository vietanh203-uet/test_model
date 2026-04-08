# Epic 4: Training Pipeline

**Status:** Not Started  
**Phase:** MVP  
**FRs Covered:** FR11, FR12, FR13, FR14, FR15  
**NFRs Covered:** NFR-P2, NFR-P4, NFR-R1, NFR-R3, NFR-R4, NFR-Rep4, NFR-M2  
**Dependencies:** Epic 2 (EITDataset), Epic 3 (DiagU2RANet)

---

## Epic Goal

Implement the full training infrastructure: uncertainty-weighted multi-task loss, phased curriculum trainer, checkpoint save/resume, MLflow logging, and the `train.py` CLI entrypoint. This epic addresses the project's top technical risk — multi-task loss convergence.

---

## Stories

### Story 4.1: Uncertainty-Weighted Multi-Task Loss

**As a** researcher,  
**I want** a learnable uncertainty-weighted multi-task loss function,  
**So that** the model automatically balances reconstruction and segmentation loss contributions without manual tuning.

**Acceptance Criteria:**

**Given** model outputs dict `{"recon": T, "seg_logit": T}` and targets  
**When** `MultiTaskLoss.forward(outputs, targets)` is called  
**Then** total loss = `Σ (1/2σᵢ²) * Lᵢ + log σᵢ` per Kendall et al. 2018  
**And** `self.log_sigma` is a `nn.Parameter` tensor of shape `[num_active_heads]`  
**And** gradients flow through `log_sigma` (verified by `log_sigma.grad is not None` after backward)

**Given** Phase 1 config (reconstruction only)  
**When** loss is computed  
**Then** only reconstruction loss term is active; no segmentation loss computed

**Given** Phase 2 config  
**When** loss is computed  
**Then** both reconstruction (MSE + SSIM) and segmentation (BCE Dice) loss terms are active

**Tasks:**
- [ ] Implement `training/losses.py` — `MultiTaskLoss` class with `nn.Parameter log_sigma`
- [ ] Implement per-head loss functions: MSE+SSIM for recon, BCE+Dice for segmentation
- [ ] Expose `self.log_sigma` as optimizer parameter (separate param group)
- [ ] Phase-gate: compute only losses for keys present in `outputs` dict
- [ ] Add tensor shape comments for all intermediate loss tensors (P2)
- [ ] Unit tests in `tests/test_losses.py`: log_sigma has grad, phase-1 skip, output is scalar

**Estimated Effort:** Medium (2–4 days)

---

### Story 4.2: Checkpoint Save and Resume

**As a** researcher,  
**I want** complete checkpoint save/resume functionality including uncertainty weight parameters,  
**So that** interrupted cloud training runs (timeout/OOM) can be recovered from the last epoch.

**Acceptance Criteria:**

**Given** a completed training epoch  
**When** `checkpointing.save_checkpoint(model, optimizer, scheduler, loss_fn, epoch, metrics, config, path)` is called  
**Then** a `.pth` file is written containing: `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `log_sigma`, `config`, `val_metrics`

**Given** a checkpoint file  
**When** `checkpointing.load_checkpoint(model, optimizer, scheduler, loss_fn, path)` is called  
**Then** all state is restored exactly  
**And** `loss_fn.log_sigma` is restored from checkpoint (not re-initialized)  
**And** the function returns `starting_epoch` for trainer loop continuation

**Given** a checkpoint from Phase 2 loaded with Phase 3 config  
**When** partial load is requested  
**Then** encoder/decoder/head weights load correctly  
**And** missing keys (new `cls_head`) are reported as info, not error

**Tasks:**
- [ ] Implement `utils/checkpointing.py` — `save_checkpoint()` and `load_checkpoint()`
- [ ] Include `log_sigma` in checkpoint schema (D2.1 dependency)
- [ ] Handle partial load: report missing keys, skip unexpected keys
- [ ] Save `checkpoint_best.pth` (best val metric) and `checkpoint_last.pth` (latest epoch)
- [ ] Save config copy as `config.yaml` alongside checkpoint file

**Estimated Effort:** Small (1–2 days)

---

### Story 4.3: Trainer with Phase Gating and LR Scheduler

**As a** researcher,  
**I want** a training loop with phase-gated head activation, LR scheduler, and per-epoch MLflow logging,  
**So that** I can run the full phased curriculum from a single `python train.py --config ...` command.

**Acceptance Criteria:**

**Given** a config with `phase: 1`  
**When** training runs  
**Then** only reconstruction head is trained; segmentation head parameters are frozen  
**And** per-epoch metrics logged to MLflow: `train_loss_total`, `val_ssim_recon`, `val_rcve_recon`

**Given** a config with `phase: 2`  
**When** training runs  
**Then** both reconstruction and segmentation heads are trained  
**And** per-epoch metrics include: `val_dice_seg`, `val_hausdorff_seg` (in addition to recon metrics)

**Given** training is interrupted and resumed from checkpoint  
**When** `python train.py --config ... --resume checkpoint_last.pth`  
**Then** training continues from the saved epoch, LR schedule continues correctly  
**And** MLflow run is resumed (same run ID)

**Given** Linear Warmup + CosineAnnealingLR (D4.2)  
**When** scheduler is initialized  
**Then** warmup lasts `config.training.warmup_epochs` epochs (default 5)  
**And** cosine decay continues to `η_min = 1e-6`

**Tasks:**
- [ ] Implement `training/trainer.py` — `Trainer` class with `train()` entrypoint
- [ ] Implement `SequentialLR(LinearLR, CosineAnnealingLR)` scheduler
- [ ] Phase gating: freeze inactive head parameters before optimizer step
- [ ] MLflow `start_run()` / `log_metric()` with P5 key convention
- [ ] Checkpoint every epoch; save best based on primary val metric
- [ ] `--resume` flag: load checkpoint and continue from saved epoch

**Estimated Effort:** Large (4–6 days)

---

### Story 4.4: Reproducibility Utilities

**As a** researcher,  
**I want** a single `set_all_seeds(seed)` utility that ensures fully deterministic training,  
**So that** identical configs always produce identical results.

**Acceptance Criteria:**

**Given** `seed: 42` in config  
**When** `set_all_seeds(42)` is called at process start in `train.py`  
**Then** `torch.manual_seed`, `torch.cuda.manual_seed_all`, `numpy.random.seed`, `random.seed` are all set  
**And** `torch.backends.cudnn.deterministic = True` and `benchmark = False` are set  
**And** two training runs with same config produce identical loss curves (NFR-R3)

**Tasks:**
- [ ] Implement `utils/reproducibility.py` — `set_all_seeds(seed: int)`
- [ ] Call `set_all_seeds(config.seed)` as the first line in `train.py` and `evaluate.py`
- [ ] Document in `docs/config-reference.md` that `seed` field is required

**Estimated Effort:** Small (< 1 day)

---

### Story 4.5: `train.py` CLI Entrypoint

**As a** researcher,  
**I want** a single `python train.py --config configs/phase1_baseline.yaml` command that orchestrates everything,  
**So that** training is fully reproducible by specifying only the config file.

**Acceptance Criteria:**

**Given** a valid config file  
**When** `python train.py --config configs/phase1_baseline.yaml`  
**Then** seeds are set, dataset is loaded, model is built, trainer starts, output dir is created at `outputs/{config_stem}_{timestamp}/`  
**And** config is validated against P3 mandatory keys before training starts  
**And** MLflow run is started with config params logged

**Given** `--resume checkpoint_last.pth` flag  
**When** training starts  
**Then** checkpoint is loaded before first epoch

**Given** an invalid config path  
**When** command is run  
**Then** `FileNotFoundError` with instructive message (not a stack trace)  

**Tasks:**
- [ ] Implement `train.py` with `argparse`: `--config`, `--resume`
- [ ] Output directory: `outputs/{Path(config).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}/`
- [ ] Copy config YAML to output directory at start
- [ ] Validate P3 mandatory keys; raise `ValueError` with missing key name if absent
- [ ] Print training summary (config stem, phase, dataset size, output path) before training

**Estimated Effort:** Small (1–2 days)

---

## Epic Acceptance (Definition of Done)

- [ ] `python train.py --config configs/phase1_baseline.yaml` runs end-to-end without errors
- [ ] Training resumes correctly from checkpoint: loss continues, LR schedule continues
- [ ] MLflow logs metrics with P5 key convention (`train_loss_total`, `val_ssim_recon`, etc.)
- [ ] Output directory `outputs/{stem}_{timestamp}/` contains checkpoint and config copy
- [ ] Two runs with identical config produce identical loss curves (NFR-R3 determinism)
- [ ] `tests/test_losses.py` passes: log_sigma has grad, phase-1 skip, scalar output
- [ ] Memory: Phase 2 training at B=2 fits within 4GB VRAM with FP16 + grad checkpoint (NFR-P4)
