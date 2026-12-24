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
(to be filled: env, SAM3 weights used, commands, results vs paper)