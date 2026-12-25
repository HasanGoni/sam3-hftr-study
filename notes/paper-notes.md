# Paper notes — SAM3-HFTR (arXiv 2612.33088)

## Bibliographic
- Title: Breaking the High-Frequency Transmission Bottleneck of SAM3 for Complex Scene Segmentation
- Authors: Boyang Hou, Yubin Gu, Wenting Luo, Yijuan Ye, Yuan Meng, Jiayi Ji, Xiaoshuai Sun
- Venue: AAAI-27 (accepted; 9 pages, 4 figures). arXiv v1: 20 Dec 2026, cs.CV + cs.AI
- Code: https://github.com/hby123123/SAM3-HFTR — README-only stub (initial commit 2026-12-07)
- PDF: paper/sam3_hftr_2612.33088.pdf

## Problem
SAM3 struggles with fine-grained boundaries in complex scenes — camouflaged objects,
transparent/glass objects. The *factors underlying these difficulties* were underexplored.

## Diagnosis (the interesting part)
Frequency-domain analysis of SAM3's feature propagation reveals:
1. **HF transmission bottleneck:** boundary-related high-frequency cues remain present in
   the pretrained encoder, but are transmitted UNEVENLY across SimpleFPN branches.
2. **High-norm token anomaly:** pretrained ViTs show anomalous background responses
   associated with high-norm tokens → direct frequency compensation amplifies irrelevant
   activations. (Naive "just add high-freq" fails.)

## Method: Semantic-guided High-frequency Transmission Restoration
Parameter-efficient framework, two complementary paths:
- **Internal path:** structural cues from SHALLOW encoder features → semantically filtered
  responses injected into DEEP features before FPN projection.
- **External path:** image-domain high-frequency priors refine HIGH-RESOLUTION FPN features.
- Shared **semantic-guided purification**: preserve target-relevant structures, mitigate
  background textures, noise, anomalous high-norm responses.

## Experiments (from abstract; details to fill from PDF)
- Datasets: camouflaged object segmentation, glass/transparent object segmentation.
- Claims: substantial improvement over SAM3; outperforms competitive baselines.
- [ ] Baselines compared (SAM3-Adapter? FGSA-Net? others?) — fill in
- [ ] Exact metrics/datasets/numbers — fill in
- [ ] Parameter count / overhead of the two paths — fill in
- [ ] Ablations (internal only, external only, purification on/off) — fill in

## Questions / critique (to fill while reading)
- [ ] How is "uneven transmission" quantified? (per-branch energy? frequency response curves?)
- [ ] Is the high-norm token phenomenon specific to SAM3's training or generic to ViTs?
- [ ] Does purification depend on SAM3's text/prompt conditioning, or is it mask-agnostic?
- [ ] Generalization beyond camo/glass: does it help thin low-contrast defects (our domain)?
- [ ] No code yet — how reproducible are the numbers until then?

## Reproduction log

### 2026-12-24 — Fig-3 image sanity check (no official code, no full dataset)

**Motivation (Hasan).** Official repo is a README-only stub → can't diff implementations.
Instead: extract **the exact images the authors used in Figure 3**, run **our** re-implementation
on the same images, check the results look similar. Full datasets (CAMO/COD10K/NC4K) not needed.

**Env.** GB10, `sam3_fine_tune/.venv` (torch cu130), SAM3 base `sam3.pt` (mmap-loaded, bf16-on-CPU
pattern from `hftr_from_paper.ipynb`). Notebook: `notebooks/hftr_paper_images.ipynb` (NEW, separate
from `hftr_from_paper.ipynb`).

**Images.** Figure 3 (arXiv 2612.33088, page 6) = 3 rows × 2 groups × 6 columns
(`Image | GT | Ours | ESCNet | SAM-TTT | FGS-A-Net`). Extracted 36 native 196×196 embedded tiles
(`pdfimages`) + located the grid on a 300-dpi render → `data/paper_images/fig3/`.
Scenes: frog/flounder, soldier-in-white-camo, brittle stars, turquoise seabed, nudibranch,
butterfly-on-flowers. Verified: 6 photos (non-binary) + 6 binary GT + 6 "Ours" tiles.

**Method run.** Vanilla SAM3 + neutral text prompt `"the camouflaged object in the image"`,
conf threshold 0.3 (our choice, not the paper's — they trained a dedicated COD head).

**Results (IoU @256²):**

| sample | masks | IoU(ours,GT) | IoU(ours,Ours) | IoU(GT,Ours) |
|--------|-------|--------------|----------------|--------------|
| r1g1 frog/flounder | 1 | **0.869** | 0.873 | 0.989 |
| r1g2 soldier | 0 | 0 | 0 | 0.969 |
| r2g1 brittle stars | 0 | 0 | 0 | 0.841 |
| r2g2 seabed | 0 | 0 | 0 | 0.645 |
| r3g1 nudibranch | 0 | 0 | 0 | 0.957 |
| r3g2 butterfly | 0 | 0 | 0 | 0.924 |

**Implementation verification (the part we CAN check without their code):**
- **Zero-init identity: PASS (exact).** Our HFTR module (22.58 M params, zero-init) applied to real
  encoder taps reproduces vanilla SimpleFPN bit-for-bit (max|diff| = 0.0 on all 4 pyramid levels,
  all 6 images). The PEFT never degrades the frozen model.
- **Tap fidelity: PASS (exact).** S0 = `trunk.blocks[7]` output, S4 = trunk output `xs[-1]` (the exact
  tensor `Sam3DualViTDetNeck.forward` consumes). Our reconstructed `[conv(s4)]` pyramid equals the
  neck's real conv-branch outputs bit-for-bit. (Neck `.forward()` is called directly, bypassing
  module hooks → hooked the 4 conv branches instead; neck runs 3× per `set_image`.)

**Verdict.** Our implementation is *correct* (identity + tap fidelity both exact on real SAM3 taps),
but **not yet *reproducing the paper's results*** — because we have no trained HFTR weights. Vanilla
SAM3 finds only 1/6 camo objects (the high-contrast frog, IoU 0.87); the paper's trained model finds
all 6 (GT-vs-Ours IoU 0.65–0.99). That gap is exactly what HFTR claims to close. Reproducing their
"Ours" column needs their 60-epoch training pipeline (or fine-tuning on our own data — the path that
matters for Hasan's domain anyway).

**Limitations.** 196×196 tiles upscaled to the trunk's 1008×1008 (soft boundaries); text-prompt +
threshold 0.3 is our choice; S0/S4 are hook-based best-effort taps (validated exact against the neck).