# Epic 3: Model Architecture

**Status:** Not Started  
**Phase:** MVP (Phase 1–2); Story 3.5 = Phase 3 (Growth)  
**FRs Covered:** FR10, FR15, FR16  
**NFRs Covered:** NFR-P4  
**Dependencies:** Epic 2 (data contract: input shape `[B,208]`, output shapes defined)

---

## Epic Goal

Implement the complete `Diag-U²-RA-Hybrid-Net` model — U²-CPML encoder, RAU-Net3D decoder, multi-task heads — following the architecture decisions (D3.1 dict output contract, P2 tensor shape comments, P4 key contract). The model must train within 4GB VRAM using FP16 + gradient checkpointing.

---

## Stories

### Story 3.1: U²-CPML Encoder

**As a** researcher,  
**I want** to implement the U²-CPML encoder that projects 208-dimensional voltage vectors into 3D feature maps,  
**So that** the model can learn spatial representations of lung conductivity from EIT measurements.

**Acceptance Criteria:**

**Given** an input tensor `x` of shape `[B, 208]` (float32)  
**When** `encoder.forward(x)` is called  
**Then** the output is a 3D feature map `[B, C, D, H, W]` suitable for the RAU-Net3D decoder  
**And** shape is documented in a comment at the `forward()` definition  
**And** the model uses nested RSU (Residual U-Block) architecture with dilated convolutions

**Given** batch size B=1, FP16 mode enabled  
**When** forward pass runs  
**Then** peak VRAM usage for encoder alone is ≤ 1.5GB

**Tasks:**
- [ ] Implement `model/encoder.py` — `U2CPMLEncoder` class
- [ ] Implement nested RSU blocks with dilated convolutions
- [ ] Add FCN projection layer: `[B,208]` → initial 3D feature map
- [ ] Document all intermediate tensor shapes per pattern P2
- [ ] Unit test in `tests/test_model_forward.py`: output shape, no NaN values, CPU forward pass

**Estimated Effort:** Large (5–8 days)

---

### Story 3.2: RAU-Net3D Decoder

**As a** researcher,  
**I want** to implement the RAU-Net3D decoder that reconstructs 64×64×64 volumes from encoder feature maps,  
**So that** the model can produce spatially accurate 3D reconstructions of lung conductivity.

**Acceptance Criteria:**

**Given** encoder feature maps `[B, C, D, H, W]`  
**When** `decoder.forward(features)` is called  
**Then** output is a 3D volume `[B, C_out, 64, 64, 64]`

**Given** RAU-Net3D uses recurrent attention units  
**When** implemented  
**Then** each attention module uses 3D depthwise convolutions  
**And** skip connections connect encoder stages to decoder stages  
**And** all tensor shapes are commented per pattern P2

**Tasks:**
- [ ] Implement `model/decoder.py` — `RAUNet3DDecoder` class
- [ ] Implement Recurrent Attention Units (RAU) with 3D depthwise conv
- [ ] Wire encoder skip connections into decoder
- [ ] Document all intermediate shapes per P2
- [ ] Unit test: output shape `[B,C_out,64,64,64]`, CPU forward pass

**Estimated Effort:** Large (5–8 days)

---

### Story 3.3: Reconstruction and Segmentation Heads

**As a** researcher,  
**I want** to implement the reconstruction and segmentation output heads,  
**So that** the model produces 3D conductivity volumes and binary injury segmentation masks.

**Acceptance Criteria:**

**Given** decoder output `[B, C_out, 64, 64, 64]`  
**When** `ReconHead.forward(features)` is called  
**Then** output is `[B, 64, 64, 64]` (float32, unbounded — raw reconstruction)

**When** `SegHead.forward(features)` is called  
**Then** output is `[B, 1, 64, 64, 64]` (float32, raw logits — sigmoid applied in loss)

**Given** Phase 1 config (`phase: 1`)  
**When** model `forward()` is called  
**Then** only `"recon"` key is present in output dict  

**Given** Phase 2 config (`phase: 2`)  
**When** model `forward()` is called  
**Then** both `"recon"` and `"seg_logit"` keys are present

**Tasks:**
- [ ] Implement `model/heads.py` — `ReconHead`, `SegHead` classes
- [ ] Add tensor shape comments: `# [B, 64, 64, 64]`, `# [B, 1, 64, 64, 64]`
- [ ] Unit test: output types, shapes, phase-gating behavior

**Estimated Effort:** Small (1–2 days)

---

### Story 3.4: Assembled Diag-U²-RA-Hybrid-Net

**As a** researcher,  
**I want** to assemble the complete model with phase-gated dict output,  
**So that** the training pipeline has a single model class with a stable interface contract.

**Acceptance Criteria:**

**Given** a config with `phase: 1`  
**When** `DiagU2RANet(config).forward(x)` is called with `x [B, 208]`  
**Then** returns `{"recon": Tensor[B,64,64,64]}`

**Given** a config with `phase: 2`  
**When** `DiagU2RANet(config).forward(x)` is called  
**Then** returns `{"recon": Tensor[B,64,64,64], "seg_logit": Tensor[B,1,64,64,64]}`

**Given** FP16 mode and gradient checkpointing enabled  
**When** full forward pass runs at B=2  
**Then** peak VRAM usage ≤ 4GB (NFR-P4)

**Tasks:**
- [ ] Implement `model/diag_u2_ra_net.py` — assembles encoder + decoder + heads
- [ ] Implement phase gating: instantiate only active heads based on config `phase`
- [ ] Add `forward()` docstring with input/output shapes and phase table (P2)
- [ ] Verify no positional tuple returns anywhere — only dict (P4)
- [ ] Full model unit test: phase 1, phase 2, CPU + synthetic batch, shape assertions

**Estimated Effort:** Small (1–2 days)

---

### Story 3.5: Severity Classification Head *(Growth)*

**As a** researcher,  
**I want** to add the severity classification head (0–3) to the existing model,  
**So that** I can extend to the full 3-head architecture without rewriting the training pipeline.

**Acceptance Criteria:**

**Given** a config with `phase: 3`  
**When** `DiagU2RANet(config).forward(x)` is called  
**Then** returns `{"recon": T[B,64,64,64], "seg_logit": T[B,1,64,64,64], "cls_logit": T[B,4]}`  
**And** `"cls_logit"` is raw logits for 4-class softmax

**Given** a checkpoint trained at phase 2  
**When** model is loaded with `phase: 3` config  
**Then** reconstruction and segmentation weights are preserved  
**And** only the new `ClsHead` weights are randomly initialized

**Tasks:**
- [ ] Implement `ClsHead` in `model/heads.py` — global average pool + linear → `[B,4]`
- [ ] Update `DiagU2RANet.forward()` to return `cls_logit` when `phase == 3`
- [ ] Implement partial weight loading (skip `cls_head.*` when resuming from phase 2)
- [ ] Unit test: phase 3 output keys and shapes

**Estimated Effort:** Small (1–2 days) — Growth phase

---

## Epic Acceptance (Definition of Done)

- [ ] `model/encoder.py`, `model/decoder.py`, `model/heads.py`, `model/diag_u2_ra_net.py` all implemented
- [ ] All `forward()` methods have tensor shape comments (P2)
- [ ] Phase 1 forward pass: only `"recon"` key in output dict
- [ ] Phase 2 forward pass: `"recon"` and `"seg_logit"` keys in output dict
- [ ] Full model (Phase 2) B=2 FP16 forward pass fits within 4GB VRAM (NFR-P4)
- [ ] `tests/test_model_forward.py` passes CPU-only with synthetic tensors
- [ ] No positional tuple outputs from any model component (P4)
