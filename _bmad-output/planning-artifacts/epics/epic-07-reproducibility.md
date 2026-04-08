# Epic 7: Reproducibility & Publication Readiness

**Status:** Not Started  
**Phase:** MVP  
**FRs Covered:** FR29, FR30, FR31, FR32, FR33  
**NFRs Covered:** NFR-Rep1, NFR-Rep2, NFR-Rep3, NFR-Rep4, NFR-M1, NFR-M2, NFR-M3, NFR-Port1, NFR-Port2  
**Dependencies:** Epic 4 (pretrained weights generated), Epic 5 (evaluate.py functional)

---

## Epic Goal

Prepare the project for external reproducibility and paper submission: publish pretrained weights + public test set on GitHub, complete all documentation, pin all dependencies, and verify one-command metric reproduction. This epic gates paper submission.

---

## Stories

### Story 7.1: Environment Reproducibility and Dependency Pinning

**As a** researcher,  
**I want** pinned Python and Conda environment files and complete documentation,  
**So that** any independent researcher can reproduce the ML environment in ≤ 30 minutes.

**Acceptance Criteria:**

**Given** the completed ML pipeline  
**When** `pip install -r requirements.txt` is run in a fresh Python 3.10 environment  
**Then** all package imports succeed without errors on Windows 10/11 and Ubuntu 22.04 (NFR-Port1)

**Given** `conda env create -f environment.yml`  
**When** run on a machine with Conda installed  
**Then** a complete functional environment is created (NFR-Rep1, ≤ 30 minutes)

**Given** `requirements.txt` and `environment.yml`  
**When** reviewed  
**Then** all packages have pinned versions (no unpinned `>=` or `~=` except where unavoidable)  
**And** CUDA version, PyTorch version, and OS are documented in a comment header (NFR-M3)

**Tasks:**
- [ ] Generate `requirements.txt` with `pip freeze` from working environment
- [ ] Generate `environment.yml` with `conda env export`
- [ ] Pin all critical packages: torch, torchvision, numpy, scikit-image, mlflow, pyyaml
- [ ] Add header comment: Python version, CUDA version, OS tested
- [ ] Verify clean install from scratch on Windows (test locally) and document any OS-specific steps

**Estimated Effort:** Small (1 day)

---

### Story 7.2: MATLAB Pipeline Documentation

**As a** researcher,  
**I want** complete MATLAB setup documentation that an independent researcher can follow from scratch,  
**So that** any external reader can rebuild the data pipeline independently in ≤ 90 minutes.

**Acceptance Criteria:**

**Given** `docs/matlab_setup.md`  
**When** followed on a Windows machine starting from a fresh MATLAB installation  
**Then** EIDORS is installed, netgen is on PATH, and `preprocess_lung.m` runs successfully  
**And** setup time ≤ 90 minutes (NFR-Rep2)

**Given** common setup failure: netgen PATH error on Windows  
**When** documented in `setup-troubleshooting.md`  
**Then** the fix is explicitly described with exact commands

**Given** `docs/config-reference.md`  
**When** reviewed  
**Then** every YAML field in `configs/phase1_baseline.yaml` is listed with type, default, and description (NFR-M1)

**Tasks:**
- [ ] Write `docs/matlab_setup.md`: MATLAB version, EIDORS download, netgen install, PATH configuration, test commands
- [ ] Document Windows-specific netgen PATH fix in `docs/setup-troubleshooting.md`
- [ ] Write `docs/config-reference.md`: full YAML schema documentation with all P3 mandatory fields
- [ ] Test `matlab_setup.md` end-to-end on a clean Windows environment (or document assumptions)

**Estimated Effort:** Medium (2–3 days)

---

### Story 7.3: Pretrained Weights and Public Test Set Publication

**As a** researcher,  
**I want** to publish pretrained model weights and the public held-out test set on GitHub,  
**So that** paper reviewers can independently verify all reported metrics.

**Acceptance Criteria:**

**Given** training is complete and metrics are finalized  
**When** GitHub Release `v1.0.0` is created  
**Then** release includes `diag_u2_ra_hybrid_net_v1.0.0.pth` (pretrained weights)  
**And** release includes `public_test_set_v1.0.0.zip` (1000 samples)  
**And** release notes document: training config used, reported metrics, hardware used  
**And** file checksums (SHA256) are listed in release notes

**Given** release is published  
**When** `python evaluate.py --model pretrained --model-version v1.0.0 --testset public` is run  
**Then** weights auto-download from release URL  
**And** evaluation produces metrics matching reported paper results (bit-for-bit, NFR-Rep3)

**Tasks:**
- [ ] Create GitHub Release `v1.0.0` with pretrained weights and public test set
- [ ] Compute and publish SHA256 checksums for all release artifacts
- [ ] Update `evaluate.py` default `--model-version` to `v1.0.0`
- [ ] Verify auto-download URL resolves correctly from GitHub Release asset
- [ ] Run `python evaluate.py --model pretrained --testset public` on clean machine and confirm metrics match paper

**Estimated Effort:** Small (1–2 days)

---

### Story 7.4: One-Command Reproducibility Verification

**As a** supervisor or external reviewer,  
**I want** to verify all reported paper metrics with a single command from a clean environment,  
**So that** I can confirm results are reproducible without any manual steps.

**Acceptance Criteria:**

**Given** a machine with: Python 3.10 + Conda, CUDA GPU, internet access  
**When** following exactly the steps in `README.md`:  
  1. `git clone <repo>`  
  2. `conda env create -f environment.yml && conda activate 3d-eit`  
  3. `python evaluate.py --model pretrained --testset public`  
**Then** all paper metrics are reproduced with values within ±0.001 of published results  
**And** no additional manual steps are required (NFR-Rep3)

**Given** `README.md`  
**When** reviewed  
**Then** quick-start section (≤ 5 steps) covers: environment setup, dataset setup, evaluate by pretrained, train from scratch  
**And** all reported paper metrics are listed in a table for reference

**Tasks:**
- [ ] Write `README.md` with project overview, quick-start (5 steps), full usage guide
- [ ] Include `Results` table in `README.md` with all paper metrics
- [ ] Test full clean-environment reproduction path end-to-end
- [ ] Verify `README.md` quick-start requires no steps beyond those documented

**Estimated Effort:** Small (1–2 days)

---

## Epic Acceptance (Definition of Done)

- [ ] `conda env create -f environment.yml` produces a working environment in ≤ 30 minutes (NFR-Rep1)
- [ ] `docs/matlab_setup.md` supports clean Windows MATLAB+EIDORS setup in ≤ 90 minutes (NFR-Rep2)
- [ ] GitHub Release `v1.0.0` published with weights, test set, and checksums
- [ ] `python evaluate.py --model pretrained --testset public` reproduces paper metrics exactly (NFR-Rep3)
- [ ] `README.md` quick-start verified end-to-end on clean machine
- [ ] `docs/config-reference.md` documents all YAML fields (NFR-M1)
- [ ] No hardcoded absolute paths in any script (NFR-M2)
- [ ] All packages pinned in `requirements.txt` and `environment.yml` (NFR-M3)
