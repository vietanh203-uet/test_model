---
title: "Product Brief Distillate: 3D_EIT-reconstruction"
type: llm-distillate
source: "product-brief-3D_EIT-reconstruction.md"
created: "2026-04-07"
purpose: "Token-efficient context for downstream PRD and architecture creation"
---

# Product Brief Distillate: 3D EIT Lung Reconstruction + Injury Diagnosis

## Core Identity
- **Type:** Academic research project → publishable thesis paper
- **Domain:** Medical imaging inverse problem — EIT-to-3D multi-task reconstruction & diagnosis
- **Key tension:** EIT is cheap/portable/radiation-free but low-resolution; CT is high-quality but harmful. Goal: bridge quality gap with synthetic data + multi-task DL.
- **Primary novelty:** First multi-task hybrid U²-Net for simultaneous 3D lung volume reconstruction + injury segmentation + severity classification (0–3) using real 3D Slicer segmentations and fixed grychtol2016a thorax model.

## Pipeline (ordered stages)
1. Real CT lung segmentations from 3D Slicer (≈600 healthy + many manually cut abnormal lungs) → preprocess_lung.m
2. Correct orientation, isotropic resize, place lung into 360×360×360 grid centered on grychtol2016a body center → generate lung_360.mat + Label_64
3. Load fixed thorax FEM model `adult_male_grychtol2016a_1x32` (16 electrodes, 208 measurements)
4. Map lung_mask + injury_mask into mesh using paper coordinate transform (ix=round(x+180), iy=round(y+180), iz=round(z-20))
5. Assign conductivity (lung random[0.05–0.15] ±5%, injury=0.01 or 0.3 S/m) + Gaussian noise → forward simulation in EIDORS → voltage_208.npy
6. Paired multi-task dataset (voltage + lung_mask_64 + injury_mask_64 + severity_label) → train hybrid model
7. Trained models → evaluate on held-out test set → metrics + 3D visualization

## Technical Decisions Captured
- **Simulation model:** Fixed `adult_male_grychtol2016a_1x32` (already modified to 16 electrodes)
- **Preprocessing:** preprocess_lung.m (orientation flip Y/Z + anatomy-driven placement into 360³ grid)
- **Forward tool:** EIDORS (MATLAB) with Grychtol2016.m script
- **Electrode config:** 16 electrodes, adjacent-adjacent, 208 measurements (32 electrodes as ablation option)
- **Noise:** Gaussian synthetic noise (SNR-varying)
- **Architectures:** Diag-U²-RA-Hybrid-Net (U²-CPML encoder + RAU-Net3D decoder + 3 multi-task heads)
- **Dataset target:** 5.000 – 10.000 paired samples
- **Out of scope explicitly:** Real patient EIT acquisition, real-time inference, clinical validation, sim-to-real transfer (acknowledged limitation)

## Metrics (ordered by domain priority)
1. **RCVE / Relative Error** — primary for reconstruction
2. **Dice coefficient** — injury segmentation (lung region)
3. **SSIM** — secondary for reconstruction quality
4. **Severity classification accuracy / Sensitivity** — per class (0–3)
5. **Hausdorff distance** — boundary accuracy of injury
6. All evaluated against 3D Slicer ground truth

## Known Risks & Open Questions
- **Sim-to-real gap:** Models trained on grychtol2016a simulation may not transfer directly to real EIT hardware (acknowledged; future work)
- **Injury simulation realism:** Manually cut masks vs real pathology (mitigated by random conductivity and augmentation)
- **Dataset balance:** Need to ensure sufficient samples per severity level (0–3)
- **Venue deadline:** IEEE EMBC 2026 likely passed — verify MICCAI Workshop / Physiological Measurement

## Publication Strategy
- **Primary target venues:**
  - Physiological Measurement (IOP)
  - IEEE TBME
  - MICCAI 2026 Workshop
  - Medical Physics
  - EMBC 2027 (fallback)
- **Prior work to differentiate:**
  - U²-CPML-Net (2025) — binary reconstruction only
  - RAU-Net3D — two-stage pneumothorax volume only
  - Classical baselines: NOSER, GREIT

## Scope Signals (from user)
- Direct 3D target (no 2D-first phase)
- Use real 3D Slicer segmentations + fixed grychtol2016a model
- Multi-task learning: reconstruction + injury segmentation + severity classification
- Fully synthetic data strategy (no real EIT collection in v1)
- Urgent timeline (thesis pressure)

## Rejected Ideas / Decisions
- Patient-specific FEM mesh generation (too slow) → replaced by fixed grychtol2016a + mapped lung masks
- Pure binary reconstruction (U²-CPML-Net original) → upgraded to multi-task diagnosis
- Real-time inference in v1

## Potential Bonus Contributions
- Public release of complete pipeline (preprocess_lung.m + Grychtol2016.m + PyTorch multi-task Dataset)
- Ablation on electrode count (16 vs 32) and severity distribution
- Extension to dynamic (4D) monitoring using multi-phase voltages

## Roadmap (5 milestones, ~13–17 weeks total)
- M1 (3–4w): Data pipeline (preprocess + forward simulation with grychtol2016a) → 5k–10k paired samples
- M2 (3–4w): Train Diag-U²-RA-Hybrid-Net + baselines
- M3 (2–3w): Ablation study (architecture, noise, electrode, severity balance)
- M4 (2w): Final evaluation, 3D visualization, baseline comparison
- M5 (3–4w): Paper draft + revisions + submission
