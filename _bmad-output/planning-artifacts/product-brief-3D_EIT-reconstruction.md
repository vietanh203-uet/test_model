---
title: "Product Brief: 3D Lung Reconstruction via EIT and Deep Learning"
project: 3D_EIT-reconstruction
status: "complete"
created: "2026-04-07"
updated: "2026-04-07"
inputs:
  - "user-provided project description"
  - "Q&A elicitation session"
  - "domain research synthesis (EIT/DL landscape)"
---

# Product Brief: 3D Lung Reconstruction via EIT and Deep Learning

## Executive Summary

Electrical Impedance Tomography (EIT) is a low-cost, portable, radiation-free imaging modality that infers the internal conductivity distribution of the thorax from surface electrode voltage measurements. Despite its clinical promise for continuous lung monitoring in ICU and emergency settings, classical EIT reconstruction produces blurred, artifact-prone images that cannot resolve fine lung structures.

This research project develops a **multi-task deep learning pipeline** that simultaneously performs (1) 3D lung volume reconstruction, (2) injury region segmentation, and (3) severity classification from EIT voltage measurements. The pipeline uses real CT lung segmentations from 3D Slicer (approximately 600 healthy lungs and many manually cut abnormal lungs to simulate injury). Lung masks are preprocessed and mapped into the fixed `adult_male_grychtol2016a_1x32` thorax FEM model. EIT voltages are generated via forward simulation in EIDORS. The resulting paired dataset enables training of a hybrid U²-Net-based multi-task model (Diag-U²-RA-Hybrid-Net). The work targets publication in a peer-reviewed biomedical engineering venue and includes a fully reproducible open-source pipeline.

---

## The Problem

EIT reconstruction is a fundamentally **ill-posed inverse problem**: a high-dimensional unknown 3D conductivity field must be recovered from only 208 voltage measurements (16 electrodes). Classical algorithms suffer from low spatial resolution, heavy artifacts, and sensitivity to noise. Most recent deep learning methods focus on 2D reconstruction, while full 3D volumetric reconstruction with clinical diagnosis capability remains under-explored.

The absence of large-scale paired real EIT–CT datasets makes supervised learning challenging. This project solves the problem using a fully synthetic but highly realistic data generation pipeline based on real 3D Slicer segmentations and the standard grychtol2016a thorax model.

---

## The Solution

A four-stage research pipeline combining real CT segmentation, fixed-FEM forward simulation, and multi-task deep learning:

### Stage 1 — CT Segmentation & Preprocessing
- Load real lung segmentation files (`.nii`) from 3D Slicer (600 healthy + many manually cut abnormal lungs)
- Correct orientation (flip Y and Z axes to match grychtol2016a coordinate system)
- Resize to isotropic 1 mm and place lung into 360×360×360 grid (centered on FEM body center)
- Generate `lung_360.mat` (360³ binary mask) + `Label_64` (64³ label)
- For abnormal lungs: create `injury_mask_64` and compute severity label (0–3) based on injured volume ratio

### Stage 2 — EIT Forward Simulation
- Load fixed thorax FEM model `adult_male_grychtol2016a_1x32` (16 electrodes, 208 measurements, adjacent-adjacent)
- Map lung and injury masks into the mesh using the exact paper mapping: `ix=round(x+180), iy=round(y+180), iz=round(z-20)`
- Assign conductivity: lung = random [0.05–0.15] S/m (±5% noise), injury region = 0.01 S/m (air) or 0.3 S/m (consolidation)
- Perform forward solve (homogeneous + inhomogeneous) with Gaussian noise
- Output: `voltage_208.npy` paired with `lung_mask_64.npy`, `injury_mask_64.npy`, `severity_label.txt`

### Stage 3 — Multi-Task Deep Learning Reconstruction & Diagnosis
Train and benchmark the hybrid architecture:
- **Diag-U²-RA-Hybrid-Net** (U²-CPML-Net encoder with nested RSU blocks + RAU-Net3D decoder)
- Multi-task heads: lung reconstruction, injury segmentation, severity classification (0–3)

Input: 208 voltages (reshaped to 5D/4D tensor) + auxiliary channels (injury prior / ventilation prior)  
Output: 64×64×64 lung mask + 64×64×64 injury mask + severity class

### Stage 4 — Evaluation, Visualization, and Ablation
- Quantitative metrics: SSIM/RCVE (reconstruction), Dice/Hausdorff (injury segmentation), Accuracy/Sensitivity (severity)
- Qualitative 3D rendering and slice comparison
- Ablation studies: architecture variants, electrode count, noise level, severity distribution
- Comparison against classical baselines (NOSER, GREIT)

---

## Research Novelty

| Dimension | This Work |
|---|---|
| Reconstruction target | Full 3D volumetric + injury segmentation + severity classification |
| Architecture study | First multi-task hybrid U²-Net (U²-CPML encoder + RAU decoder) for simultaneous reconstruction and diagnosis |
| Data strategy | Real 3D Slicer segmentations (healthy + manually cut injury) mapped into fixed grychtol2016a thorax model |
| Metrics | Multi-task: SSIM/RCVE + Dice/Hausdorff + severity accuracy |
| Reproducibility | Fully reproducible pipeline (`preprocess_lung.m` → `Grychtol2016.m` → PyTorch Dataset) |

**Primary novelty claim:** First multi-task hybrid U²-Net framework for simultaneous 3D lung volume reconstruction, injury region segmentation, and severity classification from EIT voltages, using real 3D Slicer segmentations and the standard grychtol2016a thorax FEM model.

---

## Who This Serves

**Primary — Research community:**  
Provides a validated, reproducible 3D multi-task EIT pipeline for lung reconstruction and diagnosis.

**Secondary — Students and educators:**  
Lowers the barrier to entry with complete open-source MATLAB + PyTorch code.

**Future — Clinicians:**  
Enables radiation-free bedside lung injury monitoring with severity assessment in ICU settings.

---

## Success Criteria

| Metric | Target |
|---|---|
| SSIM (lung reconstruction) | ≥ 0.80 |
| Dice (injury segmentation) | ≥ 0.75 |
| Severity classification accuracy | ≥ 0.85 |
| RCVE (relative compression volume error) | ≤ 0.15 |
| Improvement over NOSER/GREIT | Statistically significant on all metrics |
| Training dataset | 5.000 – 10.000 paired samples |
| Reproducibility | Pipeline fully documented and public on GitHub |

---

## Scope

### In Scope (Thesis Deliverable)
- Preprocessing pipeline (`preprocess_lung.m`)
- Forward simulation pipeline (`Grychtol2016.m` with grychtol2016a model)
- Multi-task hybrid model training and evaluation
- Quantitative multi-metric framework + 3D visualization
- Ablation studies and baseline comparison
- Research paper

### Out of Scope (v1)
- Real patient EIT data acquisition
- Real-time inference optimization
- Clinical validation / IRB studies
- Sim-to-real transfer (acknowledged limitation)
- Anatomy beyond lungs

---

## Roadmap

| Milestone | Deliverable | Est. Duration |
|---|---|---|
| **M1: Data Pipeline** | Preprocess all .nii → 360³ masks → forward simulation with grychtol2016a → 5k–10k paired samples | 3–4 weeks |
| **M2: Baseline Models** | Train Diag-U²-RA-Hybrid-Net + baselines, initial metrics | 3–4 weeks |
| **M3: Ablation & Variants** | Architecture variants, noise/electrode sensitivity, severity balance study | 2–3 weeks |
| **M4: Evaluation & Visualization** | Final metrics, 3D renders, baseline comparison | 2 weeks |
| **M5: Paper** | Draft, review, submission | 3–4 weeks |

**Total: ~13–17 weeks**

**Target venues:** Physiological Measurement, IEEE TBME, MICCAI Workshop, Medical Physics.

---

## Vision

This project establishes the first open-source multi-task EIT pipeline for simultaneous 3D lung reconstruction and injury diagnosis using a standard grychtol2016a model. It bridges the gap between high-quality CT anatomy and practical bedside EIT, enabling radiation-free, real-time lung injury monitoring in resource-limited clinical settings.
