# sam3-hftr-study

Understanding + testing repo for:

**Breaking the High-Frequency Transmission Bottleneck of SAM3 for Complex Scene Segmentation**
Boyang Hou, Yubin Gu, Wenting Luo, Yijuan Ye, Yuan Meng, Jiayi Ji, Xiaoshuai Sun —
arXiv [2612.33088](https://arxiv.org/abs/2612.33088), submitted 20 Dec 2026. **Accepted to AAAI-27** (9 pages, 4 figures).

![SAM3 standard pipeline vs SAM3-HFTR](docs/sam3-hftr-flow.svg)

*Process flow: top = standard SAM3 (SimpleFPN projects only S4 → boundary HF cues lost);
bottom = this paper (internal DWT path into S4 + external image-prior path into P0/P1,
both gated by a shared semantic gate). Editable source: [docs/sam3-hftr-flow.excalidraw](docs/sam3-hftr-flow.excalidraw)
(drag onto [excalidraw.com](https://excalidraw.com)).*
Official code: https://github.com/hby123123/SAM3-HFTR — ⚠️ **README-only stub as of 2026-12-24**
(single "initial commit" 2026-12-07, no implementation). Vendored as a pinned submodule under
`vendor/SAM3-HFTR` so we can detect when code actually lands.

## Core idea (30-second version)

SAM3 generalizes well but fails on fine-grained boundaries in complex scenes — especially
camouflaged and transparent/glass objects. The paper's contribution is first a **diagnosis**,
then a fix:

**Diagnosis (frequency-domain analysis of SAM3's feature propagation):**
1. Boundary-related high-frequency cues ARE present in the pretrained encoder, but are
   **unevenly transmitted across SimpleFPN branches** → the "high-frequency transmission bottleneck".
2. High-norm tokens in pretrained ViTs carry **anomalous background responses** → naive
   frequency compensation amplifies irrelevant activations (noise, background texture).

**Fix — Semantic-guided High-frequency Transmission Restoration (parameter-efficient):**
- **Internal path:** extracts structural cues from shallow encoder features, injects
  semantically filtered responses into deep features *before* FPN projection.
- **External path:** uses image-domain high-frequency priors to refine high-resolution FPN features.
- Both paths share a **semantic-guided purification** mechanism: keep target-relevant
  structures, suppress background textures/noise/anomalous high-norm responses.

**Results:** substantial SAM3 improvements on camouflaged, glass, and transparent object
segmentation benchmarks; outperforms competitive baselines (incl. SAM3-Adapter, FGSA-Net per our digest).

## Why it matters to us

Thin, low-contrast defect boundaries in X-ray inspection are exactly the "high-frequency
cues lost in FPN transmission" failure mode. If the diagnosis holds, it suggests a cheap,
backbone-free fix for SAM3-based defect segmentation — and a diagnostic tool (per-branch
frequency analysis) we can reuse on our own fine-tunes.

## Repo layout

```
paper/sam3_hftr_2612.33088.pdf   # the paper (1.7 MB)
notes/paper-notes.md             # working notes (diagnosis, method, questions)
experiments/                     # our test scripts + results (test plan inside)
vendor/SAM3-HFTR/                # official repo submodule (currently README-only)
```

## Quickstart — test it

⚠️ No official implementation yet, so testing is two-track:

```bash
# Track A (now): independently verify the DIAGNOSIS with stock SAM3 —
# frequency-domain analysis of SimpleFPN branch features on camouflaged/glass samples.
# See experiments/README.md for the plan.

# Track B (when code lands): update the submodule and run their benchmarks.
cd vendor/SAM3-HFTR && git fetch && git log --oneline -5   # check for new commits
```

## Status

- [x] Repo created (local + GitHub), paper PDF vendored, code repo pinned (stub)
- [ ] Read paper, fill `notes/paper-notes.md`
- [ ] Track A: reproduce the bottleneck analysis with stock SAM3 (GPU needed)
- [ ] Watch `hby123123/SAM3-HFTR` for code release; run Track B when available
- [ ] Assess transfer to X-ray defect boundaries