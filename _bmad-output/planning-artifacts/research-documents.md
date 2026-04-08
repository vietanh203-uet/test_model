# Research Documents

## Key References
- U²-CPML-Net (Li et al., Measurement, 2025) — Base architecture for 3D EIT reconstruction
- RAU-Net3D (Li et al., Measurement, 2025) — Residual + Attention decoder for pneumothorax volume assessment
- Grychtol et al. (2016) — adult_male_grychtol2016a thorax FEM model (standardized model used)
- preprocess_lung.m — Custom script for CT → 360³ lung mask mapping
- Grychtol2016.m — EIDORS forward simulation script (16 electrodes, 208 measurements)

## Data Sources
- Public CT datasets: LIDC-IDRI + additional open-source lung CT volumes
- Lung segmentation: Exported from 3D Slicer (healthy + manually cut injury masks)
- Injury simulation: Manual cutting in 3D Slicer to simulate pneumothorax/atelectasis

## Simulation Tools
- EIDORS v3.12-ng (MATLAB) — Forward solver
- Fixed thorax model: `adult_male_grychtol2016a_1x32` (16 electrodes, adjacent-adjacent protocol)
- Conductivity assignment: Lung = random [0.05–0.15] S/m ±5%, Injury = 0.01 S/m (air) or 0.3 S/m (consolidation)

## Technical Notes
- Coordinate mapping: `ix = round(x + 180), iy = round(y + 180), iz = round(z - 20)`
- Paired dataset format: .npy files (voltage_208.npy, lung_mask_64.npy, injury_mask_64.npy, severity_label.txt)
- Model input: 208 voltages reshaped to 5D tensor [B, 1, 64, 64, 64] via FCN projection

## Related Work & Gaps
- Most DL-EIT papers: Single-task, geometric phantoms, 2D only
- Gap addressed: First multi-task (reconstruction + segmentation + severity) on real CT-derived anatomy using community-standard FEM model