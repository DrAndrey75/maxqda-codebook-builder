# AGENTS.md

## Cursor Cloud specific instructions

This repo is an **offline CLI pipeline** (no long-running service). It turns an XLSX source codebook plus a local PDF/TXT corpus into a MAXQDA-ready dictionary at `output/maxqda_codebook.xlsx`. Pipeline overview and tuning knobs are documented in `README.md`.

Cloud-specific notes:

- Dependencies install into a project-local virtualenv at `libs/venv` (the `libs/` dir is gitignored, matching `setup_env.bat`). Run scripts via `libs/venv/bin/python <script>.py`. The startup update script refreshes this venv.
- `run_pipeline.bat` is Windows-only. On Linux, run the equivalent Python steps directly (same order/args as the `.bat`): `preprocess_codebook.py` → `mine_abbreviations_schwartz_hearst.py` → `abbrev_knowledge_base.py` → `context_abbrev_classifier_patched.py` → `build_codebook.py`.
- The input corpus folder `primery/` ships empty (only `.gitkeep`); its contents are gitignored. You must add your own `.pdf`/`.txt` documents before running, or the matching steps produce nothing.
- Gotcha: `mine_abbreviations_schwartz_hearst.py` only reads `*.pdf` files and raises `KeyError: 'count'` if it finds **zero** abbreviation pairs (e.g. a TXT-only corpus). The core matcher `build_codebook.py` accepts both PDF and TXT, so to test the end-to-end build with only TXT input, run `build_codebook.py` directly against an existing cleaned codebook (e.g. `codebook/common.cleaned.xlsx` produced by `preprocess_codebook.py`).
- `preprocess_codebook.py` reads `codebook/common_without_brackets.xlsx` (the only tracked codebook file) and writes intermediate artifacts into `codebook/` (gitignored except the source xlsx).
- There is no automated test suite or lint config in this repo.
