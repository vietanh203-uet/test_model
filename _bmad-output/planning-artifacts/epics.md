---
stepsCompleted:
  - step-01-validate-prerequisites
  - step-02-design-epics
inputDocuments:
  - "_bmad-output/planning-artifacts/prd.md"
  - "_bmad-output/planning-artifacts/architecture.md"
status: complete
completedAt: "2026-04-08"
---

# Diag-U²-RA-Hybrid-Net — Epic Breakdown Index

## Overview

This document is the **index and table of contents** for the complete epic and story breakdown of the `3D_EIT-reconstruction` project. Each epic lives in its own file under `epics/` for modular management and independent implementation tracking.

**Project:** Diag-U²-RA-Hybrid-Net — 3D EIT Multi-Task Deep Learning Pipeline  
**Scope:** MVP (Phases 1–3) + Growth annotations  
**Total Epics:** 8 | **Total Stories:** 32

---

## Requirements Inventory Summary

### Functional Requirements (37 FRs)

| Group | FRs | Description |
|---|---|---|
| FR Area 1 | FR1–FR6 | Data Engineering Pipeline (MATLAB) |
| FR Area 2 | FR7–FR9 | Dataset Management & Validation |
| FR Area 3 | FR10–FR16 | Model Training & Optimization |
| FR Area 4 | FR17–FR21 | Evaluation & Benchmarking |
| FR Area 5 | FR22–FR24 | Inference & Prediction |
| FR Area 6 | FR25–FR28 | Visualization & Reporting |
| FR Area 7 | FR29–FR33 | Reproducibility & Publication Readiness |
| FR Area 8 | FR34–FR37 | Experiment Management & Tracking |

### Non-Functional Requirements (17 NFRs)

| Category | NFRs |
|---|---|
| Performance | NFR-P1–P5 |
| Reliability | NFR-R1–R4 |
| Reproducibility | NFR-Rep1–Rep4 |
| Maintainability | NFR-M1–M3 |
| Portability | NFR-Port1–Port2 |

### Architectural Requirements

| Decision | Impact |
|---|---|
| Custom Python scaffold (Step 3) | Directory structure, entrypoints, module layout |
| Learnable uncertainty loss (D2.1) | `training/losses.py`, `utils/checkpointing.py` |
| Phase-gating via YAML `phase:` flag (D2.2) | `training/trainer.py`, `configs/` |
| Model output `dict` contract (D3.1) | All modules consuming model outputs |
| Fixed CSV split manifests (D1.3) | `splits/`, `dataset/eit_dataset.py` |
| Linear Warmup + CosineAnnealingLR (D4.2) | `training/trainer.py` |
| GitHub Release + Zenodo (D5.1) | `evaluate.py` auto-download |
| Minimal GitHub Actions CI (D5.2) | `.github/workflows/ci.yml` |

### FR Coverage Map

| Epic | FRs Covered | NFRs Covered |
|---|---|---|
| Epic 1 — Data Engineering Pipeline | FR1–FR6 | NFR-P3, NFR-Rep2 |
| Epic 2 — Dataset Management & Validation | FR7–FR9 | NFR-R2, NFR-R4, NFR-Rep4 |
| Epic 3 — Model Architecture | FR10, FR15, FR16 | NFR-P4 |
| Epic 4 — Training Pipeline | FR11–FR15 | NFR-P2, NFR-P4, NFR-R1, NFR-R3, NFR-R4, NFR-Rep4, NFR-M2 |
| Epic 5 — Evaluation & Benchmarking | FR17–FR21 | NFR-P1, NFR-P5, NFR-Rep3 |
| Epic 6 — Inference & Visualization | FR22–FR27 | NFR-P1 |
| Epic 7 — Reproducibility & Publication | FR29–FR33 | NFR-Rep1–4, NFR-M1–3, NFR-Port1–2 |
| Epic 8 — Experiment Management | FR34–FR37 | NFR-R4, NFR-Rep4 |

---

## Epic List

| # | Epic | File | Phase | Stories |
|---|---|---|---|---|
| 1 | Data Engineering Pipeline (MATLAB) | [epics/epic-01-data-pipeline.md](epics/epic-01-data-pipeline.md) | MVP | 4 |
| 2 | Dataset Management & Validation | [epics/epic-02-dataset-management.md](epics/epic-02-dataset-management.md) | MVP | 3 |
| 3 | Model Architecture | [epics/epic-03-model-architecture.md](epics/epic-03-model-architecture.md) | MVP | 5 |
| 4 | Training Pipeline | [epics/epic-04-training-pipeline.md](epics/epic-04-training-pipeline.md) | MVP | 5 |
| 5 | Evaluation & Benchmarking | [epics/epic-05-evaluation.md](epics/epic-05-evaluation.md) | MVP | 4 |
| 6 | Inference & Visualization | [epics/epic-06-inference-visualization.md](epics/epic-06-inference-visualization.md) | MVP | 4 |
| 7 | Reproducibility & Publication Readiness | [epics/epic-07-reproducibility.md](epics/epic-07-reproducibility.md) | MVP | 4 |
| 8 | Experiment Management & Tracking | [epics/epic-08-experiment-management.md](epics/epic-08-experiment-management.md) | MVP | 3 |

---

## Implementation Sequence

```
Epic 1 (Data Pipeline) → Epic 2 (Dataset Validation)
                              ↓
                         Epic 3 (Model Architecture)
                              ↓
                         Epic 4 (Training Pipeline)
                              ↓
              ┌──────────────┤
              ↓              ↓
         Epic 5           Epic 6
      (Evaluation)    (Inference & Viz)
              ↓              ↓
              └──────────────┤
                             ↓
                        Epic 7 (Reproducibility)
                             ↓
                        Epic 8 (Experiment Mgmt)
                        [runs throughout all epics]
```

Epic 8 (Experiment Management) is a cross-cutting concern — MLflow setup and config management are established in Epic 4 and maintained across all subsequent epics.
