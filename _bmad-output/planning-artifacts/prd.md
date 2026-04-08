---
stepsCompleted:
  - step-01-init
  - step-02-discovery
  - step-02b-vision
  - step-02c-executive-summary
  - step-03-success
  - step-04-journeys
  - step-05-domain
  - step-06-innovation
  - step-07-project-type
  - step-08-scoping
  - step-09-functional
  - step-10-nonfunctional
  - step-11-polish
inputDocuments:
  - "_bmad-output/planning-artifacts/product-brief-3D_EIT-reconstruction.md"
  - "_bmad-output/planning-artifacts/product-brief-3D_EIT-reconstruction-distillate.md"
workflowType: 'prd'
classification:
  projectType: "scientific_research_pipeline"
  projectTypeDetail: "dual-system (MATLAB data pipeline + PyTorch ML pipeline)"
  domain: "biomedical_engineering"
  domainDetail: "EIT inverse problem, medical imaging, multi-task deep learning"
  complexity: "high"
  complexityDetail: "algorithmically novel + dual-pipeline architecture + multi-task optimization tension"
  projectContext: "greenfield"
  deliveryStrategy: "phased (reconstruction → segmentation → severity classification)"
---

# Product Requirements Document - 3D_EIT-reconstruction

**Author:** VietAnhVu  
**Date:** 2026-04-07

## Executive Summary

This research develops **Diag-U²-RA-Hybrid-Net**, a multi-task deep learning framework that simultaneously performs 3D lung volume reconstruction, injury region segmentation, and severity classification (grades 0–3) directly from EIT voltage measurements. Using only 208 voltage values from a standard 16-electrode adjacent-drive protocol, the model produces in a single forward pass three clinically relevant outputs: a high-resolution 3D lung volume, a voxel-level injury segmentation mask, and a severity grade.

The fundamental challenge is the severely ill-posed nature of 3D EIT reconstruction. While recent deep learning methods have advanced 3D reconstruction, most remain limited to single-task imaging and do not provide diagnostic information on lung injury location and severity. No existing open-source tool offers a unified, end-to-end trainable architecture that combines reconstruction with injury diagnosis.

To overcome the lack of paired clinical EIT–CT data, we introduce a fully reproducible synthetic data pipeline based entirely on EIDORS. Real lung segmentations from 3D Slicer (approximately 600 healthy cases and numerous manually simulated injury cases) are mapped onto the standardized `adult_male_grychtol2016a_1x32` thorax FEM model. Tissue-specific conductivity values are assigned and EIDORS forward simulation is performed to generate 5,000–10,000 paired training samples.

The primary contribution is the first multi-task hybrid architecture that integrates a U²-CPML encoder (nested RSU blocks with dilated convolutions for multi-scale ill-posed feature extraction) with a RAU-Net3D decoder and three specialized heads. By leveraging real CT-derived geometries on a community-accepted thorax model, the framework ensures both anatomical realism and high reproducibility. This turns EIT from a passive imaging modality into a practical tool for joint reconstruction and clinical diagnosis of lung injury.

The work provides a validated, open-source pipeline that lowers the barrier for 3D EIT research and offers a promising direction toward radiation-free bedside lung injury monitoring in ICU settings.

## Key Innovations

- **Multi-task learning**: The first architecture that jointly performs 3D reconstruction, injury segmentation, and severity classification (0–3) in a single forward pass.
- **Realistic data generation**: Uses real 3D Slicer lung segmentations (healthy + manually cut injury) mapped onto the standardized grychtol2016a thorax FEM model via EIDORS.
- **Reproducibility**: Relies entirely on the fixed grychtol2016a model and scripted EIDORS pipeline, ensuring community-comparable and fully reproducible results.
- **Timing**: Leverages mature U²-Net/attention mechanisms and growing clinical demand for radiation-free lung monitoring post-COVID/ARDS.

**The researcher "aha moment"**: Running a single forward pass on 208 voltages and receiving simultaneously a 3D lung reconstruction (SSIM ≥ 0.80), injury segmentation mask (Dice ≥ 0.75), and severity classification (accuracy ≥ 0.85) — turning EIT into a complete diagnostic tool.

## Project Classification

| Dimension      | Value |
|----------------|-------|
| **Project Type** | Scientific Research Pipeline — dual-system (MATLAB data engineering + PyTorch ML pipeline) |
| **Domain**       | Biomedical Engineering — EIT inverse problem, medical imaging, multi-task deep learning |
| **Complexity**   | High — algorithmically novel, dual-pipeline architecture, multi-task optimization tension |
| **Context**      | Greenfield — no existing codebase |
| **Delivery**     | Phased — reconstruction → injury segmentation → severity classification |
| **Output**       | Peer-reviewed publication + open-source reproducible pipeline |

## Success Criteria

### User Success

- A medical imaging researcher can run the complete inference pipeline (208 voltages → 3D reconstruction + injury mask + severity grade) in a **single forward pass** without any post-hoc processing.
- A Year-4 undergraduate student with no prior EIT experience can reproduce the full data pipeline (M1: `.nii` → EIDORS → paired dataset) by following the README **without contacting the authors**, in ≤ 4 hours on hardware with GPU ≥ RTX 4070Ti.
- A researcher evaluating the tool can directly compare results with prior work (U²-CPML-Net, RAU-Net3D, NOSER, GREIT) using the provided evaluation scripts and standardized metrics.
- The open-source pipeline is adopted and cited by at least one external group within 6 months of publication (GitHub ≥ 50 stars as proxy signal).

### Business / Research Success

| Goal                     | Target |
|--------------------------|--------|
| **Primary publication**  | Accepted at Q1 journal (Physiological Measurement, IEEE TBME) or MICCAI Workshop |
| **Minimum acceptable**   | Q1 journal or MICCAI Workshop — lower-tier conference proceedings do not satisfy thesis requirement |
| **Open-source impact**   | ≥ 50 GitHub stars within 6 months post-publication |
| **Reproducibility**      | Pipeline reproducible from raw `.nii` CT scans by independent researcher in ≤ 4 hours on RTX 4070Ti+ hardware |
| **Timeline**             | Paper submitted within thesis deadline; MVP (reconstruction + segmentation) complete before Growth phase begins |

### Technical Success

#### Reconstruction Head (Task 1 — required for MVP)

| Metric | Acceptable | Stretch Goal | Benchmark Reference |
|--------|------------|--------------|---------------------|
| **SSIM** | ≥ 0.80 | ≥ 0.85 | U²-CPML-Net (> 0.85 on healthy synthetic data) |
| **RCVE** (Relative Compression Volume Error) | ≤ 0.15 | ≤ 0.12 | — |

#### Injury Segmentation Head (Task 2 — required for MVP)

| Metric | Acceptable | Stretch Goal | Notes |
|--------|------------|--------------|-------|
| **Dice coefficient** | ≥ 0.75 | ≥ 0.80 | Ground truth = manually cut mask (high quality, some boundary noise) |
| **Hausdorff distance** | ≤ 5 voxels (64³ grid) | ≤ 3.5 voxels | Boundary accuracy |

#### Severity Classification Head (Task 3 — Growth phase, not MVP)

| Metric | Target | Notes |
|--------|--------|-------|
| **Overall accuracy** | ≥ 0.82 | Across 4 severity levels (0–3) |
| **Sensitivity (severity 2–3)** | ≥ 0.75 | Clinically critical: moderate/severe cases not missed |

#### Baseline Comparison (all phases)
- Statistical improvement over NOSER and GREIT on all primary metrics (p < 0.05)
- All evaluations performed on held-out test set (never seen during training)

### Measurable Outcomes
- Training dataset: 5,000–10,000 paired samples (voltage + lung mask + injury mask + severity label)
- All scripts (MATLAB + PyTorch) have inline comments and are accompanied by `requirements.txt` / `environment.yml`
- Evaluation report generated automatically from evaluation script (no manual result collection)

---

## Product Scope

### MVP — Minimum Viable Product (Paper Submission Target)
- Complete MATLAB data pipeline: `preprocess_lung.m` → `Grychtol2016.m` → paired dataset
- PyTorch Dataset loader + training loop for **2-head model** (Reconstruction + Injury Segmentation)
- Diag-U²-RA-Hybrid-Net with shared encoder + 2 active output heads
- Evaluation framework: SSIM, RCVE, Dice, Hausdorff vs NOSER/GREIT baselines
- 2D slice visualization: axial/sagittal/coronal with injury mask overlay (sufficient for paper figures)
- README sufficient for independent reproduction (≤ 4 hours on RTX 4070Ti+)
- Research paper draft covering 2-head architecture, synthetic dataset, and quantitative evaluation

### Growth Features (Post-Submission / Full Thesis Version)
- **Severity Classification Head** (head 3): overall accuracy ≥ 0.82, sensitivity ≥ 0.75 for severity 2–3
- Full ablation study: architecture depth, electrode count (16 vs 32), noise level, severity class balance
- Extended dataset with more injury pattern diversity
- Model comparison: Attention U-Net, lightweight variants

### Vision (Future Work — Acknowledged in Paper)
- Sim-to-real transfer on real EIT hardware
- Real-time inference optimization for ICU deployment
- Clinical validation study (IRB-approved)
- Extension beyond lungs (cardiac, multi-organ)
- Dynamic 4D monitoring using multi-phase voltages

---

## User Journeys

### Journey 1 — Minh: The Researcher Who Needed a 3D EIT Baseline *(Primary User — Happy Path)*

**Persona:** Minh, 28, PhD candidate in biomedical engineering. He is writing a paper on deep learning-based EIT reconstruction and has been building his own model for 6 months. His results are promising, but he has no credible baseline to compare against — every paper he cites uses different datasets, different FEM models, and different evaluation metrics. His supervisor keeps asking: "How do we know this is better than existing methods?"

**Opening Scene:** Minh finds the Diag-U²-RA-Hybrid-Net paper on Google Scholar at 11pm. The abstract mentions a fully reproducible pipeline using real CT-derived geometries and the standardized grychtol2016a thorax model — the same model he has been using. He clicks the GitHub link.

**Rising Action:** Within 10 minutes he understands the full pipeline structure. He clones the repo, follows the README step by step, and after 90 minutes his first batch of 500 paired samples is generated. He runs the provided evaluation script against NOSER and GREIT baselines — every number matches the paper exactly. *The pipeline is reproducible.*

**Climax:** Minh runs his own model on the same held-out test set using the same evaluation framework. He gets SSIM = 0.81 vs 0.79. His model is marginally better on reconstruction — but the paper's injury segmentation (Dice = 0.76) is something his model cannot do. He has found both a credible baseline and a clear direction for extension.

**Resolution:** Minh cites the paper as his primary baseline. He extends the architecture by adding a fourth output head. His paper is accepted at IEEE TBME.

**Journey Requirements Revealed:**
- Standardized evaluation scripts that accept any model's predictions
- Published paper metrics must exactly match running the open-source evaluation script
- Fixed, documented train/val/test split with random seed
- `requirements.txt` / `environment.yml` matching the paper's experimental environment

---

### Journey 2 — Linh: The Student Who Almost Gave Up on EIDORS *(Primary User — Edge Case / Reproducibility Stress Test)*

**Persona:** Linh, 22, Year-4 undergraduate in biomedical engineering. Her thesis topic is EIT lung reconstruction. She has Python skills but has never used MATLAB or EIDORS before. Her supervisor hands her the paper and says: "Start by reproducing their data pipeline." She has two months before her first thesis checkpoint.

**Opening Scene:** Linh opens the GitHub repo on a Monday morning. She sees the words "EIDORS," "FEM mesh," and "grychtol2016a model" for the first time. She Googles EIDORS. The official documentation is from 2019. Her stomach drops.

**Rising Action:** Linh installs MATLAB and follows the README's Environment Setup section. She gets an error: `netgen` binary not found. She checks the README troubleshooting section — it is there: "On Windows, netgen must be added to PATH manually. See `docs/setup-troubleshooting.md`." She follows the instructions. 45 minutes later, the error is gone. She runs `preprocess_lung.m` on the first `.nii` file. It produces `lung_360.mat`. *It worked.*

**Climax:** Four hours after opening her laptop, Linh has run the complete M1 pipeline on 20 CT scans and generated 20 paired samples. She opens the provided visualization script, renders the first 3D lung volume, and sends a screenshot to her supervisor: "I reproduced M1. The pipeline works exactly as the paper describes." She did not need to contact the authors.

**Resolution:** Linh generates 2,000 samples over two weeks and uses the PyTorch dataset loader to begin training experiments for her thesis.

**Journey Requirements Revealed:**
- README must cover Windows-specific EIDORS/netgen setup (not Linux only)
- `docs/setup-troubleshooting.md` covering the top 5 most common setup errors
- MATLAB scripts must print progress logs (user must know the process is running, not frozen)
- Quick-start validation: run on 5 sample `.nii` files to verify setup before full generation
- Output visualization script included for immediate confirmation that data is correct

---

### Journey 3 — Prof. Hoàng: The Reviewer Who Needed to Trust the Numbers *(Secondary User — Thesis Supervisor / Paper Reviewer)*

**Persona:** Prof. Hoàng, 52, associate professor in biomedical engineering and occasional conference paper reviewer. He receives the Diag-U²-RA-Hybrid-Net manuscript for review. Experienced with EIT literature, he is skeptical of synthetic data claims. His primary concern: *Are these numbers real, or cherry-picked?*

**Journey:** He clones the repository and runs `python evaluate.py --model pretrained --testset public`. The script downloads pretrained weights and the public test set, runs inference, and prints a metrics table. Every number matches the paper. He runs NOSER and GREIT baselines using the same script — the improvement is confirmed. He checks the random seed in the code — fixed and documented. He writes in his review: *"All reported metrics were independently verified. The methodology is sound."*

**Journey Requirements Revealed:**
- Pre-trained model weights available for download
- Public held-out test set downloadable separately from training data
- Single-command evaluation: `python evaluate.py --model pretrained --testset public`
- Fixed random seeds documented in both code and paper
- NOSER and GREIT baseline implementations included in the evaluation script

---

### Journey 4 — Dr. Sarah: The Clinician Who Imagines a Future Without CT Scanners *(Vision User — Future / Post-MVP)*

**Persona:** Dr. Sarah, 38, ICU physician at a district hospital with no CT scanner available after 10pm. She has a bedside EIT device but its built-in reconstruction produces blurry 2D images insufficient for injury localization. She reads about Diag-U²-RA-Hybrid-Net in a clinical newsletter two years after publication.

**Future Vision Scene:** Dr. Sarah's patient is deteriorating. She suspects pneumothorax but cannot get CT until morning. She uploads 10 seconds of EIT voltage data. Within 3 seconds she sees a 3D lung render, a red-highlighted region in the right upper lobe, and a severity grade: "2 — Moderate injury detected." She calls the surgical team.

**Journey Requirements Revealed (Vision scope — explicitly out of MVP):**
- Real-time or near-real-time inference (< 5 seconds on standard hardware)
- Simple file-upload interface (no CLI, no Python required)
- Severity output with confidence score and visual injury highlight
- Sim-to-real validation on actual EIT hardware measurements

---

### Journey Requirements Summary

| Capability Area | Revealed By | Phase |
|---|---|---|
| Standardized single-command evaluation script with reproducible metrics | Minh, Prof. Hoàng | MVP |
| Fixed train/val/test split with documented random seed | Minh, Prof. Hoàng | MVP |
| Pre-trained model weights + public test set download | Prof. Hoàng | MVP |
| Windows-compatible EIDORS/netgen setup guide | Linh | MVP |
| `docs/setup-troubleshooting.md` (top 5 common errors) | Linh | MVP |
| Progress logging in all MATLAB scripts | Linh | MVP |
| Quick-start validation on 5 sample `.nii` files | Linh | MVP |
| 3D visualization script included in repo | Minh, Linh | MVP |
| Severity output with confidence score + visual injury highlight | Dr. Sarah | Vision |
| Real-time inference + file-upload interface | Dr. Sarah | Vision |
| Sim-to-real hardware validation | Dr. Sarah | Vision |

## Domain-Specific Requirements

**Research Integrity & Reproducibility**
- Dataset split (train/val/test) must be fixed and versioned before training begins (`dataset_split.json` with documented random seed). Split file is committed to repository and never modified post-hoc.
- Every training run is driven by a YAML config file (`configs/experiment_XXX.yaml`). Reproducible via single command: `python train.py --config configs/experiment_001.yaml`.
- All hyperparameters, random seeds, loss curves, and metrics are automatically logged using MLflow (primary) or Weights & Biases / TensorBoard + CSV summary (fallback). No manual result transcription allowed.
- Evaluation is performed with a single command on a separate, public held-out test set: `python evaluate.py --model pretrained --testset public`. Reported results must exactly match the script output.
- All random seeds are fixed and documented in both code and paper.

**Data Provenance & Ethics**
- CT data is sourced from public datasets (primarily LIDC-IDRI and other open-source collections). All sources must be cited with original licenses acknowledged.
- Injury masks are synthetically simulated via manual cutting in 3D Slicer by a single researcher. Because injuries are simulated (not clinically labeled), inter-annotator agreement is not applicable.
- No IRB/ethics approval is required. All CT data is publicly available and de-identified. Paper must explicitly state: "All CT data used in this study is publicly available and de-identified. Injury regions are synthetically simulated and do not represent real clinical cases."
- All code and derived data will be released under the **MIT License**. Original CT datasets remain under their respective licenses.

**Clinical Safety & Research Scope Disclaimer**
The following disclaimer must appear prominently in the paper (Methods/Discussion section) and repository README:

> "This tool is intended for research purposes only and is not approved for clinical diagnosis or patient care. All outputs (reconstructions, injury masks, and severity grades) are generated from synthetically simulated data and have not been clinically validated. Model outputs must not be used as the sole basis for medical decisions."

**Validation Methodology**
- All quantitative claims must be evaluated on a held-out test set never seen during training or hyperparameter tuning.
- Comparison against classical baselines (NOSER, GREIT) must use the same test set and the same evaluation script.
- Statistical significance (p < 0.05) must be reported for all primary metric improvements.

**Computational Resource Transparency**
- Paper must report training hardware (GPU model, VRAM, training time per epoch, total training time).
- Inference time per sample must be reported (ms/sample on stated hardware).
- Minimum hardware requirements must be clearly stated in the README.

---

## Innovation & Novel Patterns

### Detected Innovation Areas

**1. First Multi-Task Architecture for EIT Diagnosis (Primary Innovation)**  
Existing DL-EIT methods treat the inverse problem as single-task reconstruction. Diag-U²-RA-Hybrid-Net reframes the task entirely — from “what does the lung look like?” to “is there injury, where is it, and how severe?” — in a single end-to-end forward pass. The shared-encoder multi-task design exploits the structural correlation between reconstruction and diagnosis, providing implicit regularization for the ill-posed inverse problem. No prior published work combines 3D reconstruction, injury segmentation, and severity classification (0–3) in one unified, end-to-end trainable EIT architecture.

**2. Anatomically Realistic Synthetic Data Strategy**  
Most EIT deep learning papers rely on geometric phantoms or idealized meshes. This project generates 5,000–10,000 paired samples from real patient lung geometries extracted from 3D Slicer (LIDC-IDRI and similar public CT datasets), mapped onto the standardized grychtol2016a thorax FEM model using EIDORS. This produces a large-scale, anatomically accurate, and fully reproducible dataset — a methodological contribution that enables clinically meaningful multi-task learning.

**3. Adaptation of U²-CPML Encoder for 3D Ill-Posed Inverse Problems**  
U²-Net’s nested RSU (Residual U-block) architecture was originally designed for 2D salient object detection. Adapting it as a 3D encoder for EIT — where the input is highly under-determined (208 voltages) — requires non-trivial modifications (dilated convolutions and multi-scale feature extraction). This adaptation itself is a novel architectural application for ill-posed inverse problems in medical imaging.

**4. Standardized Community Benchmark**  
By using the fixed grychtol2016a model with consistent electrode configuration and public CT-derived data, the pipeline becomes a reproducible baseline that other researchers can directly compare against — addressing a long-standing reproducibility gap in EIT literature.

### Market Context & Competitive Landscape

| Existing Work              | Approach                          | Limitation vs This Project |
|----------------------------|-----------------------------------|----------------------------|
| U²-CPML-Net (2025)         | 3D reconstruction only            | No injury segmentation or severity classification |
| RAU-Net3D                  | Two-stage pipeline                | Error propagation between stages |
| Hamilton & Hauptmann (2018)| 2D single-task reconstruction     | Limited to 2D, no diagnosis |
| NOSER / GREIT              | Classical regularization          | No learning capability |

**Gap Statement**  
No existing published method combines 3D EIT reconstruction with injury segmentation and severity classification in a unified, end-to-end differentiable architecture trained on anatomically realistic synthetic data.

### Validation Approach
- Architecture novelty validated by ablation studies (removing individual heads demonstrates benefit of joint training).
- Data strategy novelty validated by comparing real CT-derived data vs geometric phantom data.
- All claims benchmarked against U²-CPML-Net, RAU-Net3D, NOSER, and GREIT on the same held-out test set.

### Risk Mitigation

| Innovation Risk                          | Mitigation |
|------------------------------------------|------------|
| Multi-task loss conflict                 | Phased training + uncertainty-weighted multi-task loss |
| Excessive parameters in 3D U²-Net        | Gradient checkpointing + cloud GPU training |
| Simulated injury not realistic enough    | Random conductivity & shape augmentation; explicit limitation statement in paper |
| Reviewer skepticism on synthetic data    | Explicit sim-to-real discussion + citation of successful precedents |

---

## Scientific Research Pipeline — Technical Requirements

### Project-Type Overview

This is a **dual-pipeline research system** with a hard interface boundary between two independent subsystems:

1. **MATLAB Data Pipeline** (`preprocess_lung.m` + `Grychtol2016.m`) — CT segmentation, FEM mapping, EIT forward simulation → produces paired training dataset
2. **Python/PyTorch ML Pipeline** (`dataset.py`, `train.py`, `evaluate.py`, `inference.py`) — model training, evaluation, inference → consumes paired dataset

The two subsystems are fully decoupled. The MATLAB pipeline is run once to generate the dataset; the PyTorch pipeline is run iteratively for experiments. Neither subsystem has a runtime dependency on the other.

### Language & Environment Matrix

| Component | Language / Framework | Target Version | Notes |
|---|---|---|---|
| Data preprocessing | MATLAB | R2023b or R2024a | Tested stable with EIDORS v3.12-ng |
| FEM forward simulation | EIDORS | v3.12-ng | Requires netgen binary (PATH config required on Windows) |
| Model training & evaluation | Python | 3.10 (primary), 3.11 (supported) | — |
| Deep learning framework | PyTorch | 2.0.1 + CUDA 11.8 | Compatible with driver 462.62; upgrade path to PyTorch 2.1+ with CUDA 12.1 documented |
| Experiment tracking | MLflow | ≥ 2.0 | Fallback: Weights & Biases or TensorBoard + CSV |
| Visualization | Python (matplotlib / plotly / pyvista) | TBD | 3D volumetric rendering of reconstruction output |

**Environment files provided:**
- `requirements.txt` — pinned Python package versions
- `environment.yml` — Conda environment with all dependencies
- `matlab_setup.md` — MATLAB + EIDORS + netgen installation guide (Windows + Linux)

### Hardware Constraints & Adaptations

- **Development hardware:** RTX 3050 Laptop (4GB VRAM) — primary development and debugging
- **Training adaptations:** Gradient checkpointing enabled; batch size 4–8; mixed precision (FP16) recommended
- **Full training:** Cloud GPU required (Colab Pro / Kaggle T4/P100 / RTX 4070Ti+)
- **README must state:** Minimum 8GB VRAM for full training; inference possible on 4GB VRAM with batch size 1

### Dataset Interface Contract (MATLAB → PyTorch)

**Format:** NumPy binary (`.npy`) — official cross-pipeline interface standard

**Directory structure per sample:**
```
dataset/
  sample_00001/
    voltage_208.npy       # shape [208], float32 — EIT voltage vector
    lung_mask_64.npy      # shape [64, 64, 64], uint8 — lung volume ground truth
    injury_mask_64.npy    # shape [64, 64, 64], uint8 — injury region ground truth
    severity_label.txt    # single integer (0–3) — severity grade
  sample_00002/
    ...
dataset_split.json        # fixed train/val/test split with random seed
```

MATLAB scripts output `.mat` files for internal debugging, then a conversion script (`convert_dataset.py` or `mat2npy.m`) produces canonical `.npy` format. PyTorch `EITDataset` reads directly from sample folders.

### Model Architecture — Input/Output Specification

**Input pipeline:**
```
voltage_208.npy [208]
  → FCN projection layer
  → reshape [B, 1, 64, 64, 64]
  → (optional) concatenate auxiliary channel → [B, 2, 64, 64, 64]
  → U²-CPML encoder
```

**Output heads:**
```
Shared encoder
  ├── Head 1 (Reconstruction): [B, 1, 64, 64, 64] — lung conductivity volume
  ├── Head 2 (Segmentation):   [B, 1, 64, 64, 64] — injury binary mask (sigmoid)
  └── Head 3 (Classification): [B, 4]              — severity logits 0–3 [Growth phase]
```

### Installation & Entry Points

| Command | Purpose |
|---|---|
| `python train.py --config configs/experiment_001.yaml` | Train model with full experiment config |
| `python evaluate.py --model pretrained --testset public` | Reproduce paper metrics on public test set |
| `python inference.py --input voltage_208.npy --output_dir ./results/` | Run inference on new voltage input |
| `python visualize.py --sample sample_00001` | 3D visualization of reconstruction + injury overlay |
| `python dataset/validate_setup.py --samples 5` | Quick-start validation: verify pipeline produced valid samples |

**`inference.py` outputs (per run):**
- `lung_mask_64.npy` — reconstructed 3D lung volume
- `injury_mask_64.npy` — predicted injury segmentation mask
- `severity_grade.txt` — predicted severity (0–3) + confidence score
- `visualization.html` *(optional flag)* — interactive 3D render

### Code Quality Requirements

- All MATLAB scripts must have inline comments explaining each processing stage
- All Python modules must have docstrings on public functions
- `configs/` directory contains one YAML file per experiment; schema documented in `docs/config-reference.md`
- All random seeds set via `torch.manual_seed()` and `numpy.random.seed()` and documented in config YAML
- No hardcoded paths — all paths resolved from config or CLI arguments

---

## Project Scoping & Phased Development

### MVP Strategy & Philosophy

**MVP Approach:** Problem-solving MVP — deliver a reproducible, publication-ready research pipeline that proves the core hypothesis: a single multi-task network can simultaneously reconstruct 3D EIT conductivity distributions and localize lung injuries with clinically meaningful accuracy, all in a single forward pass.

**Reproducibility-First Gate:** Before any paper submission, the following must be publicly available on GitHub and verifiable with a single command:
- Public held-out test set (stratified 20% split, never seen during training)
- Pretrained model weights
- One-command evaluation: `python evaluate.py --model pretrained --testset public`

This gate is non-negotiable — it is the primary reproducibility signal for reviewers.

**Resource Requirements:** 1 researcher (primary developer) + MATLAB R2023b/R2024a + EIDORS v3.12-ng (data), Python 3.10 + PyTorch 2.0.1 (ML), cloud GPU for full training (Colab Pro / Kaggle T4/P100 / RTX 4070Ti+).

---

### MVP Feature Set (Phase 1)

**Core User Journeys Supported:**
- **Minh (primary researcher):** Full pipeline — from CT scan segmentation in 3D Slicer through EIDORS simulation through PyTorch training to paper-ready metrics and figures.
- **Prof. Hoàng (supervisor/reviewer):** Direct reproducibility verification via pretrained weights and public test set — no re-training required.

**Must-Have Capabilities:**

| Capability | Rationale |
|---|---|
| MATLAB pipeline: `preprocess_lung.m` + `Grychtol2016.m` → `.npy` dataset | Foundation — no dataset, no ML training |
| `EITDataset` PyTorch loader (voltage + lung + injury masks) | Core data interface; cannot train without |
| Diag-U²-RA-Hybrid-Net **2-head only** (reconstruction + injury segmentation) | MVP hypothesis: prove joint EIT reconstruction + injury localization in single pass |
| `train.py` with phased training curriculum | Risk mitigation for multi-task convergence (staged head activation) |
| `evaluate.py --model pretrained --testset public` | Hard reproducibility gate — required before paper submission |
| `dataset/validate_setup.py --samples 5` | Quick-start environment validation; catches dataset errors before training |
| 2D slice visualization: axial / sagittal / coronal slices with injury mask overlay | Sufficient for all paper figures and evaluation; reviewers prioritize metrics over 3D render |
| Public held-out test set + pretrained weights hosted on GitHub | Required for reviewer reproducibility verification |
| Ablation study: single-task baseline vs. 2-head multi-task model | Proves multi-task benefit; essential scientific contribution for paper |
| `docs/config-reference.md` + `matlab_setup.md` | Reproducibility documentation — reviewer can rebuild environment from scratch |

**Explicitly Out-of-Scope for MVP:**

| Feature | Reason | Phase |
|---|---|---|
| Severity classification head (3rd output head) | Multi-task risk — add only after 2-head model validated | Growth |
| 3D volumetric rendering (pyvista / matplotlib 3D) | Nice-to-have; 2D slices are sufficient for paper | Growth |
| MATLAB ↔ Python end-to-end automation harness | Decoupled pipelines are adequate for research workflow | Post-MVP |
| Real patient EIT data validation | Requires IRB; Vision-phase clinical exploration | Vision |
| Multi-FEM geometry support (pediatric, lateral) | Beyond initial scope; single `grychtol2016a` FEM is sufficient | Vision |

---

### Post-MVP Features

**Phase 2 — Growth (post-submission / revision cycle):**
- Add severity classification head (0–3) → complete Diag-U²-RA-Hybrid-Net 3-head architecture
- Severity head ablation study (2-head vs. 3-head performance delta)
- 3D volumetric rendering with pyvista — enhanced paper figures and supplementary materials
- MATLAB ↔ Python pipeline automation (single-command full dataset generation)
- Expanded dataset: 10,000+ samples with diverse injury morphologies and locations
- Hyperparameter sweep: loss weight optimization, learning rate scheduler comparison

**Phase 3 — Vision (open research extension):**
- Clinical feasibility demonstration with real EIT hardware (Sciospec / SciEIT measurement system)
- Real patient data validation (requires IRB-approved dataset)
- Student-accessible tutorial notebooks with step-by-step walkthrough
- Multi-FEM geometry support (pediatric FEM model, lateral patient positioning)
- Cross-dataset generalization study
- Prospective clinical pilot integration support

---

### Risk Mitigation Strategy

**Primary Technical Risk — Multi-Task Loss Convergence:**

Three output heads (reconstruction, segmentation, classification) create competing gradient flows. Mitigation is built into the training curriculum:

1. **Phased curriculum training (staged head activation):**
   - Stage 1: Pre-train reconstruction head alone ($L_{recon}$ only) — establish stable encoder representation
   - Stage 2: Freeze encoder, train segmentation head — establish spatial alignment
   - Stage 3: Joint fine-tuning reconstruction + segmentation with uncertainty-weighted loss
   - Stage 4 *(Growth)*: Add severity head with independent learning rate

2. **Uncertainty-weighted multi-task loss** (Kendall et al., 2018): automatically balance loss scales via learned homoscedastic uncertainty parameters; prevents any single task from dominating gradient updates.

3. **Gradient checkpointing + mixed precision (FP16):** Enables larger effective batch size; reduces memory pressure during joint training.

4. **Per-head early stopping + best-checkpoint recovery:** Monitor per-task validation metrics independently; restore best checkpoint if joint training diverges.

**Compute Risk — GPU Memory (MITIGATED):**
- Development/debugging: RTX 3050 4GB (gradient checkpointing + batch size 4–8 + FP16)
- Full training: Cloud GPU mandatory (Colab Pro / Kaggle P100/T4 / RTX 4070Ti+)
- README required hardware statement: "Minimum 8GB VRAM for full training; inference possible at 4GB VRAM with batch size 1"

**Data Generation Risk — EIDORS Throughput (MEDIUM):**
- Mitigation: Batch MATLAB simulation with `parfor` parallelism
- Strategy: Pre-generate full dataset before ML training begins (decouple pipelines fully)
- Fallback: Cloud compute for dataset generation if local throughput is insufficient

**Reproducibility Risk (ADDRESSED BY MVP GATE):**
- Public test set (stratified 20% hold-out, fixed `dataset_split.json`) + pretrained weights = hard gate before paper submission
- `evaluate.py --model pretrained --testset public` must pass one-command verification
- `dataset/validate_setup.py` catches environment mismatches before reviewer reproduction attempt

---

## Functional Requirements

### FR Area 1 — Data Engineering Pipeline (MATLAB)

- **FR1:** Researcher can preprocess CT scan volumes (DICOM/NIfTI) into 3D lung segmentation masks at 64×64×64 resolution using 3D Slicer exports
- **FR2:** Researcher can simulate EIT forward measurements using the fixed `adult_male_grychtol2016a_1x32` FEM model (16 electrodes, 208 measurements, adjacent-adjacent protocol) for any given lung conductivity distribution
- **FR3:** Researcher can generate synthetic injury regions by applying controlled conductivity modifications (location, shape, extent) to healthy lung masks
- **FR4:** Researcher can assign severity labels (0–3) to each simulated sample based on defined injury criteria (extent/coverage thresholds)
- **FR5:** Researcher can export paired dataset samples to the canonical `.npy` interface format (`voltage_208.npy`, `lung_mask_64.npy`, `injury_mask_64.npy`, `severity_label.txt`)
- **FR6:** Researcher can run MATLAB simulation in batches using parallel execution to accelerate dataset generation

### FR Area 2 — Dataset Management & Validation

- **FR7:** Researcher can generate and fix a stratified train/validation/test split stored in `dataset_split.json` with a documented random seed
- **FR8:** Researcher can validate dataset integrity and sample completeness before ML training begins with a single command
- **FR9:** Researcher can inspect dataset statistics: sample counts per severity class, split ratios, voltage/mask shape conformance

### FR Area 3 — Model Training & Optimization

- **FR10:** Researcher can train the 2-head Diag-U²-RA-Hybrid-Net (reconstruction head + segmentation head) using a phased curriculum (sequential head activation)
- **FR11:** Researcher can configure all training hyperparameters (learning rate, batch size, loss weights, epoch counts, scheduler) via YAML experiment config files
- **FR12:** Researcher can resume training from any saved checkpoint without data pipeline reinitialization
- **FR13:** Researcher can monitor per-head training and validation metrics independently during joint training sessions
- **FR14:** Researcher can enable gradient checkpointing and mixed precision (FP16) training to fit models within 4–8GB VRAM
- **FR15:** Researcher can use uncertainty-weighted multi-task loss with automatically learned per-task weighting parameters
- **FR16 *(Growth)*:** Researcher can add and train the severity classification head (0–3) to the 2-head model without rewriting the training pipeline

### FR Area 4 — Evaluation & Benchmarking

- **FR17:** Researcher can evaluate model performance on the held-out public test set and generate a full metrics report (SSIM, RCVE, Dice, Hausdorff distance)
- **FR18:** Researcher can run evaluation using only pretrained weights — no access to training data or training code required
- **FR19:** Researcher can benchmark the model against established baselines (U²-CPML-Net, RAU-Net3D, NOSER, GREIT) using the same held-out test set
- **FR20:** Researcher can conduct ablation studies comparing: single-task reconstruction baseline, single-task segmentation baseline, and 2-head multi-task variant
- **FR21:** Supervisor / external reviewer can independently verify all reported paper metrics with a single one-command evaluation (`python evaluate.py --model pretrained --testset public`)

### FR Area 5 — Inference & Prediction

- **FR22:** Researcher can run inference on a new EIT voltage input file and receive: reconstructed lung volume, predicted injury segmentation mask, and predicted severity grade with confidence score
- **FR23:** Researcher can run batch inference on a directory of voltage input files
- **FR24:** System can produce machine-readable inference outputs (`.npy` mask files + `.txt` severity/confidence) for downstream analysis scripts

### FR Area 6 — Visualization & Reporting

- **FR25:** Researcher can generate 2D slice visualizations (axial, sagittal, coronal planes) of any reconstruction output with injury mask overlay for inspection and paper figures
- **FR26:** Researcher can produce side-by-side comparison figures showing predicted vs. ground truth reconstruction and segmentation in 2D slices
- **FR27:** Researcher can export visualization outputs in publication-ready formats (PNG, PDF, SVG)
- **FR28 *(Growth)*:** Researcher can generate 3D volumetric renders of reconstruction output and injury segmentation for supplementary materials and enhanced paper figures

### FR Area 7 — Reproducibility & Publication Readiness

- **FR29:** Researcher can reproduce the exact training environment via pinned `requirements.txt` and `environment.yml` Conda definition
- **FR30:** Researcher can set and record all random seeds through experiment config YAML for fully deterministic training and evaluation runs
- **FR31:** Researcher can host and share the public held-out test set and pretrained model weights on GitHub for reviewer access
- **FR32:** Any external reader can rebuild the complete MATLAB data pipeline by following `matlab_setup.md` alone (MATLAB + EIDORS + netgen installation)
- **FR33:** Any external reader can reproduce reported evaluation metrics without access to training data, using only pretrained weights and the public test set

### FR Area 8 — Experiment Management & Tracking

- **FR34:** Researcher can create, version, and organize multiple named experiment configurations in `configs/` with one YAML file per experiment
- **FR35:** Researcher can log experiment metrics, hyperparameters, and model artifacts using MLflow (fallback: TensorBoard + CSV log)
- **FR36:** Researcher can compare metrics across multiple experiment runs to identify best-performing configuration
- **FR37:** Researcher can document experiment narrative and observations alongside metric logs (config YAML comments + MLflow notes)

---

## Non-Functional Requirements

### Performance

| NFR | Requirement | Rationale |
|---|---|---|
| **NFR-P1: Inference latency** | Single-sample inference (208 voltages → 3 outputs) completes in ≤ 500ms on hardware with CUDA GPU (≥ RTX 3050) | Required for practical research use; paper must report this number |
| **NFR-P2: Training throughput** | Full training run (5,000 samples, 100 epochs) completes within 24 hours on cloud GPU (T4/P100 class) | Ensures the training cycle is feasible within a thesis timeline |
| **NFR-P3: Dataset generation throughput** | MATLAB EIDORS forward simulation produces ≥ 1 sample/minute per MATLAB worker; `parfor` target: 5 samples/minute on 4-core machine | Pre-generation must complete before ML training starts; throughput determines dataset scale feasibility |
| **NFR-P4: Memory — training** | Full 2-head model trains within 8GB VRAM (gradient checkpointing + FP16); inference runs within 4GB VRAM at batch size 1 | Ensures development on RTX 3050; full training on accessible cloud tier (Colab T4 = 16GB) |
| **NFR-P5: Evaluation runtime** | `python evaluate.py --model pretrained --testset public` completes full metrics report in ≤ 10 minutes on 1000-sample test set with CUDA GPU | Reviewer verification must be practically feasible in a single session |

### Reliability

| NFR | Requirement | Rationale |
|---|---|---|
| **NFR-R1: Checkpoint durability** | Training pipeline saves model checkpoint after every epoch; interrupted training can be resumed from last epoch without data pipeline reinitialization | Loss of training progress on cloud (timeout/OOM) is a realistic risk; must be recoverable |
| **NFR-R2: Dataset integrity** | `dataset/validate_setup.py` detects and reports corrupted, missing, or shape-nonconforming samples before training begins | Prevents silent training failures caused by dataset errors |
| **NFR-R3: Deterministic evaluation** | Identical random seeds + pretrained weights + public test set always produce identical metric outputs, bit-for-bit, across supported platforms (Linux/Windows + CUDA 11.8) | Core reproducibility requirement; underpins reviewer trust |
| **NFR-R4: Experiment isolation** | Each experiment run writes to its own output directory (keyed by config filename + timestamp); no run overwrites another’s checkpoints, logs, or results | Supports parallel experimentation without accidental data loss |

### Reproducibility (Research-Specific)

| NFR | Requirement | Rationale |
|---|---|---|
| **NFR-Rep1: Environment rebuild time** | An independent researcher with Python + Conda installed can reproduce the full ML environment from `environment.yml` in ≤ 30 minutes on a machine with internet access | Reviewer should not be blocked by environment setup |
| **NFR-Rep2: MATLAB setup documentation** | An independent researcher following `matlab_setup.md` can install MATLAB + EIDORS + netgen and run `preprocess_lung.m` successfully on Windows in ≤ 90 minutes | Based on Linh journey: 45 min documented recovery from netgen PATH error |
| **NFR-Rep3: One-command metric reproduction** | All metrics reported in the paper are exactly reproduced by `python evaluate.py --model pretrained --testset public` — no manual steps, no environment-specific variation | Non-negotiable gate before paper submission |
| **NFR-Rep4: Config-complete experiments** | Any training run can be fully reconstructed from its YAML config file alone (all paths, seeds, hyperparameters, architecture choices explicitly listed) | Enables ablation study reproduction by any lab member or external reader |

### Maintainability

| NFR | Requirement | Rationale |
|---|---|---|
| **NFR-M1: Code documentation** | All public Python functions have docstrings; all MATLAB processing stages have inline comments; `docs/config-reference.md` documents every YAML field | Ensures future contributors (including thesis committee) can read the code |
| **NFR-M2: Path independence** | No hardcoded absolute paths in any script; all file paths resolved from YAML config or CLI arguments | Repository must work unchanged on any machine after `git clone` |
| **NFR-M3: Dependency pinning** | `requirements.txt` pins all Python package versions; `environment.yml` is a complete Conda export; MATLAB + EIDORS version is stated in `matlab_setup.md` | Prevents silent breakage from upstream package upgrades |

### Portability

| NFR | Requirement | Rationale |
|---|---|---|
| **NFR-Port1: OS support** | Python ML pipeline tested on Windows 10/11 and Ubuntu 22.04; MATLAB pipeline documented for both OS (with Windows-specific netgen PATH note) | Linh journey + reviewer independence requires Windows support explicit documentation |
| **NFR-Port2: Cloud compatibility** | PyTorch training pipeline runs without modification on Colab Pro (T4/A100) and Kaggle (P100/T4) — only `--config` path argument changes | Cloud GPU is the full-training path; must be frictionless |
