# AGENTS.md

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `HasanGoni/sam3-hftr-study`; use the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` at the repo root + `docs/adr/`. See `docs/agents/domain.md`.

---

# Repo context for agents

Study/reproduction repo for **SAM3-HFTR** (arXiv 2612.33088, AAAI-27). The official repo
(`hby123123/SAM3-HFTR`) is a README-only stub, pinned as submodule `vendor/SAM3-HFTR`; everything
here is reimplemented from the paper text and verified against the real local SAM3 checkpoint.
Start with `README.md` (paper summary + status checklist) and `notes/paper-notes.md` (reproduction log).

## Runtime environment (critical — wrong env = meaningless checks)

- **Notebooks do NOT run in this repo's `.venv`** (it only has nbdev/fastcore). They run with
  `~/workspace/projects/git_data/sam3_fine_tune/.venv` (torch 2.13.0+cu130, CUDA on GB10).
- Absolute paths hardcoded inside the notebooks (machine-specific, verified to exist 2026-12-27):
  - `sam3` package source: `~/workspace/projects/git_data/sam3_fine_tune` (added via `sys.path`)
  - checkpoint: `~/workspace/projects/Models/models--facebook--sam3/sam3.pt` (~3.45 GB)
  - BPE vocab: same dir, `bpe_simple_vocab_16e6.txt.gz`
- **Shared-memory box** (121 GB unified, shared with vLLM): load the checkpoint with the
  mmap pattern (monkey-patch `torch.load(mmap=True)`, translate file objects via `f.name`),
  build the model on CPU, cast to bf16 **on CPU**, then `.cuda()` → load peak ~8 GB instead of ~11.
  Never run both notebooks' models at once; shut any live kernel before an nbconvert run (CUDA OOM).
- SAM3's ViT trunk is **RoPE-locked to 1008×1008** (72×72 token grid). Don't shrink the input;
  shrink precision instead.
- **bf16 dtype rule:** internal math may be fp32 (cuFFT rejects bf16), but every helper must
  **return in the input dtype** (`.to(h.dtype)`) or downstream bf16 convs explode.

## Notebooks (both fully executed, outputs committed — treat as records)

- `notebooks/hftr_from_paper.ipynb` — literate reimplementation §0–§10 (13/13 cells have real
  outputs). Source of truth for the implementation; `experiments/sam3_hftr.py` is its consolidated
  module (`SAM3HFTR`, one-call `hftr_enhance`). Docstrings cite paper equations + the check that
  validated each component.
- `notebooks/hftr_paper_images.ipynb` — Fig-3 sanity check on the authors' own images (6/6 outputs):
  zero-init identity + tap fidelity both exact; vanilla SAM3 finds 1/6 camo objects vs paper's 6/6.
- Re-running needs GPU + the venv above. Use `jupyter-nbconvert --execute` with a long per-cell
  timeout (~800 s); heavy cells (model load, 1008² forward) stay in their own cells. The
  **lt-program** skill has the full workflow and the pitfall list (pixel_unshuffle channel order,
  hook return values, progress-marker debugging, mask prompt calibration).

## Gitignored data (NOT in the repo — regenerate before re-running)

- `data/paper_images/fig3/` — 36 native 196×196 tiles from paper Figure 3 (page 6): 6 scenes ×
  columns `Image | GT | Ours | ESCNet | SAM-TTT | FGS-A-Net`, named `{r}g{c}c{n}_{Column}.png`,
  plus generated artifacts `our_masks.npz` and `comparison_montage.png`.
  `hftr_paper_images.ipynb` asserts these exist. Regeneration recipe: render page 6 at 300 dpi to
  locate the grid, extract embedded tiles with `pdfimages -all paper/sam3_hftr_2612.33088.pdf`.
- Never commit dataset images, weights, or `*.pt/*.ckpt/*.safetensors` (see `.gitignore`).

## SAM3 hook quirks (verified on the real model, 2026-12-24)

- `Sam3Processor` does not expose encoder internals, and the neck is called as `.forward(samples)`
  — a direct method call that **bypasses module-level forward hooks**.
- Working tap points: `trunk.blocks[7]` output → S0 (shallow); trunk module output `xs[-1]` → S4
  (the exact tensor the neck consumes); each **neck conv branch** (fires via `__call__`) → true
  pyramid levels. Tap fidelity was verified bit-exact against the neck's real conv outputs.
- Forward hooks must return `None` — PyTorch replaces the module output with the hook's return.

## Company-data policy (X-ray / defect datasets)

- **Never commit or push company X-ray/defect imagery, dataset paths, or dataset filenames**
  (`sam3_data/...`, `10cat_...`, `*Missing Lead*`, chip/part IDs). They are company property.
- Local-only copies of anything derived from them (e.g. executed notebook variants with X-ray
  renders) go under `data/private_local_only/` — gitignored, never added.
- The public notebook `notebooks/hftr_from_paper.ipynb` shows §9b visuals on the COCO cat photo
  only. On 2026-12-27 the X-ray renders + dataset path were scrubbed from the working tree AND
  from git history (filter-branch rewrite + force push) after the repo went public.
- Before making any repo public or pushing: `git grep -IinE "(sam3_data|10cat|panda_matrix|
  Missing Lead|xray)"` over tracked files and scan notebook outputs for embedded base64 images.

## Current state / next steps

- Done: paper notes, literate reimplementation, consolidated module, Fig-3 sanity check.
- **Not done:** Track A (reproduce the HF-transmission diagnosis with stock SAM3 — plan in
  `experiments/README.md`), watching the submodule for code release, X-ray domain transfer.
- No trained HFTR weights exist (60-epoch pipeline out of scope) → our masks are vanilla SAM3;
  we measure the gap to the paper's results, we don't reproduce them.