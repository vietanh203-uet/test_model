# Project Context

## Project Overview
This is a scientific research project focused on developing a **multi-task deep learning pipeline for 3D Electrical Impedance Tomography (EIT)** of the lungs. The system simultaneously performs:
- 3D lung volume reconstruction
- Injury region segmentation
- Severity classification (grades 0–3)

The goal is to turn EIT from a passive imaging tool into a practical, radiation-free bedside lung injury diagnostic assistant.

## Core Problem
EIT is a severely ill-posed inverse problem (only 208 voltage measurements from 16 electrodes → full 3D conductivity field). Existing deep learning methods are mostly limited to single-task reconstruction and do not address clinical diagnostic needs (injury location + severity).

## Core Hypothesis
A single multi-task hybrid U²-Net architecture, trained on anatomically realistic synthetic data generated from real CT segmentations mapped onto the standardized grychtol2016a thorax FEM model, can jointly solve reconstruction, injury segmentation, and severity classification in one forward pass with clinically meaningful accuracy.

## Why Now (2026)
- Mature U²-Net and attention mechanisms suitable for ill-posed inverse problems
- Community-accepted grychtol2016a thorax model + stable EIDORS
- Powerful 3D Slicer tools allowing scalable realistic injury simulation
- Rising clinical demand for radiation-free bedside lung monitoring (post-COVID ARDS/pneumothorax)

## Key Constraints & Assumptions
- Fully synthetic data pipeline (no real paired EIT-CT data in MVP)
- Fixed grychtol2016a thorax model (not patient-specific)
- Dual-pipeline architecture (MATLAB for data generation + PyTorch for ML)
- Phased delivery: MVP focuses on reconstruction + segmentation

## Success Vision
Create the first open-source, reproducible multi-task EIT pipeline that lowers the barrier for 3D EIT research and paves the way for practical clinical use in ICU settings.