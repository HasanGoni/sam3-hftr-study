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
notes/paper-notes.md             # working notes (diagnosis, method, reproduction log)
notebooks/hftr_from_paper.ipynb  # literate reimplementation, executed end-to-end (§0–§10)
notebooks/hftr_paper_images.ipynb# Fig-3 sanity check on the authors' own images (executed)
experiments/sam3_hftr.py         # reusable module: SAM3HFTR + hftr_enhance() one-call helper
experiments/                     # our test scripts + results (test plan inside)
vendor/SAM3-HFTR/                # official repo submodule (currently README-only)
AGENTS.md                        # agent onboarding: runtime env, paths, pitfalls, data regen
GLOSSARY.md                      # domain vocabulary (SAM3-HFTR terms + repo process terms)
data/paper_images/fig3/          # gitignored: Fig-3 tiles extracted from the PDF (recipe in AGENTS.md)
```

> **For agents/sessions:** read `AGENTS.md` first. The notebooks run in the *sam3_fine_tune* venv
> (not this repo's `.venv`), depend on gitignored `data/`, and encode several hard-won environment
> workarounds (mmap checkpoint load, bf16-on-CPU, RoPE 1008×1008 lock, hook quirks) — all documented there.

## Reimplementation from the paper (no official code)

Since the authors haven't published code, the method was reimplemented from the paper text
alone and **verified section-by-section against the real locally-cached SAM3 checkpoint**:

- `notebooks/hftr_from_paper.ipynb` — literate programming style: every section states *why*
  and *what is checked* before the code, and the committed notebook contains the actual
  execution outputs. Key verified results: Haar DWT round-trip 4.8e-07; semantic gate
  fg 0.98 / bg 0.04; zero-init adapters are **bit-identical** to vanilla SimpleFPN
  (diff [0, 0, 0, 0]); external path touches only P0/P1; internal path changes all levels;
  gradients flow to image/S0/S4. Module size at SAM3 dims: 22.58M params.
- `experiments/sam3_hftr.py` — the same verified components consolidated into one importable
  module (`SAM3HFTR`, `hftr_enhance(image, s0, s4, neck_convs, modules)`); runtime-tested
  (zero-init identity, path isolation, grad flow, bf16 forward).
- Visual comparison (§9b of the notebook): the paper's Fig. 3/4 (cropped into `docs/`) next to
  our own renders on a natural photo (COCO val2017) — image priors, semantic-gate maps, deep
  taps S0/S4, vanilla-vs-HFTR pyramids with |diff|, and decoder masks with vanilla vs
  HFTR-injected features (prompt "person", untrained adapters). An earlier revision also
  rendered an industrial X-ray chip; those renders and the dataset path were removed on
  2026-12-27 (company-data policy — see AGENTS.md).

Environment notes that shaped the notebook (all documented inside it): SAM3's ViT trunk is
RoPE-locked to 1008×1008 (72×72 token grid); bf16 is required to fit the trunk on this
shared-memory box; the checkpoint is memory-mapped and the model built on CPU to keep the
load peak ~8 GB; the semantic gate returns in the input dtype so bf16 convs never see fp32.

What is **not** reproduced: the paper's benchmark numbers (Table 1) — that needs training
(60 epochs, their data) which is out of scope while the official code is a stub.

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
- [x] Read paper, fill `notes/paper-notes.md`
- [x] Reimplement the method from the paper text as an executed literate notebook (§0–§10)
- [x] Consolidate verified components into `experiments/sam3_hftr.py` (runtime-tested)
- [x] Fig-3 image sanity check (`notebooks/hftr_paper_images.ipynb`): ran on the authors' own
      Figure-3 images — zero-init identity + tap fidelity both PASS (exact); vanilla SAM3 finds
      1/6 camo objects vs the paper's trained 6/6 (the gap HFTR closes). See reproduction log.
- [ ] Track A: reproduce the bottleneck analysis with stock SAM3 (GPU needed)
- [ ] Watch `hby123123/SAM3-HFTR` for code release; run Track B when available
- [ ] Assess transfer to X-ray defect boundaries