# Experiments — SAM3-HFTR test plan

Our own test scripts and results, kept separate from `vendor/SAM3-HFTR` (upstream submodule).

⚠️ Situation: official code is a README-only stub (checked 2026-12-24). So we run a
two-track plan.

## Track A — verify the DIAGNOSIS ourselves (possible now, no official code needed)

The paper's core scientific claim is diagnostic and reproducible with stock SAM3:

1. **A1 — HF transmission bottleneck:** run stock SAM3 on a few camouflaged/glass images;
   extract SimpleFPN branch features (P2/P3/P4/P5 or equivalent); compute per-branch
   frequency spectra (FFT energy by frequency band) and check whether boundary-related
   high-frequency content is unevenly transmitted across branches.
   - Reference images: a handful from COD10K/AM-2k (camo) and GDS/Transparent (glass).
2. **A2 — high-norm token anomaly:** inspect token norms in the pretrained ViT; check
   whether high-norm tokens correlate with background responses on boundary-heavy images.
3. **A3 — naive compensation fails:** apply a direct high-frequency boost (the strawman
   the paper warns about) and document the background amplification. This validates
   *why* purification is needed.

Deliverable: `results/trackA_diagnosis/REPORT.md` with spectra plots + our verdict
(does the bottleneck reproduce on stock SAM3?).

## Track B — reproduce RESULTS when code lands

1. Watch the submodule: `cd vendor/SAM3-HFTR && git fetch && git log origin/main --oneline -3`
   (or `gh api repos/hby123123/SAM3-HFTR/commits --jq '.[0].sha'` and compare to pinned SHA).
2. When implementation appears: install deps, run their benchmark scripts on
   camo + glass datasets, compare per-dataset numbers to the paper table.
3. Only then attempt any modification/extension (e.g. our X-ray defects).

## Track C — domain transfer (after A/B)

- Thin, low-contrast defect boundaries in X-ray images: does the bottleneck diagnosis
  hold there? Does the method (once available) help SAM3-based defect segmentation?

## Conventions
- One script per test: `a1_fpn_spectra.py`, `a2_token_norms.py`, ...
- Results → `results/<test-name>/` with `REPORT.md` (command, env, GPU, numbers vs paper).
- Never commit dataset images or SAM3 weights; reference paths only.