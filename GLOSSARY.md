# GLOSSARY

Domain vocabulary for this repo. Terms as used in issues, notebooks, and reports — don't drift to synonyms.

## Paper / method

- **SAM3** — Meta's segmentation model (checkpoint `sam3.pt`, local under `~/workspace/projects/Models/`). The frozen backbone everything here builds on.
- **SAM3-HFTR** — the paper's method: Semantic-guided High-frequency Transmission Restoration. Parameter-efficient dual-path adapter on top of frozen SAM3 (22.58 M params at SAM3 dims).
- **HF transmission bottleneck** — the paper's diagnosis: boundary-related high-frequency cues exist in the pretrained encoder but are transmitted unevenly across SimpleFPN branches.
- **High-norm token anomaly** — the paper's second diagnosis: high-norm ViT tokens carry anomalous background responses, so naive frequency boost amplifies noise. Purification is why the method is needed.
- **SimpleFPN** — SAM3's neck (`Sam3DualViTDetNeck`); projects only the deep tap S4, losing boundary HF cues from shallow features.
- **S0 / S4 (taps)** — hierarchical ViT taps: S0 = `trunk.blocks[7]` output (shallow), S4 = trunk output `xs[-1]` (deep; the exact tensor the neck consumes). "Tap fidelity" = our reconstruction matches the neck's real conv outputs bit-for-bit.
- **Internal path** — extracts HF cues from S0, injects semantically filtered response into S4 *before* FPN projection (paper Eqs. 2–4, 10).
- **External path** — image-domain HF priors (luminance + Gabor + FFT-HF) refining high-res FPN levels P0/P1 only (Eqs. 11–15). P2+ untouched by this path.
- **Semantic gate** — shared purification module `G(S4, H)` (Eqs. 5–9): opens on foreground (~0.98), closes on background (~0.04).
- **Zero-init identity** — safety property: with zero-init adapters the enhanced pyramid is bit-identical to vanilla SimpleFPN (max|diff| = 0.0). The PEFT must never degrade a frozen model. Verified exact on synthetic and real taps.
- **Trained vs untrained adapters** — the paper's results need 60 epochs of training on their data; our adapters are zero-init/untrained, so our masks are vanilla-SAM3 masks. We measure the gap, we don't reproduce Table 1.

## Repo / process

- **Track A** — verify the diagnosis with stock SAM3 (no official code needed). Plan: `experiments/README.md`.
- **Track B** — reproduce the paper's benchmark numbers when official code lands (watch `vendor/SAM3-HFTR`).
- **Track C** — domain transfer to thin, low-contrast X-ray defect boundaries.
- **Fig-3 tiles** — the authors' own Figure-3 images extracted natively from the PDF into gitignored `data/paper_images/fig3/` (36 tiles, 196×196). Regeneration recipe in `AGENTS.md`.
- **Lt notebook** — literate-programming notebook: every section states *why* (paper equation) and *what is checked* (acceptance criterion) before code, with real committed outputs. Method: **lt-program** skill.