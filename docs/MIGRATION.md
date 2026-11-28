# Migration to a new repository

The entire `github_portfolio/` folder is a standalone export: copy its **contents**, including `.github`, `.gitignore`, and `.gitattributes`, into an empty directory for the new repository. Do not copy the original `.git` history. Also exclude `.venv/`, `build/`, `dist/`, `.pytest_cache/`, `__pycache__/`, and `*.egg-info/`: these are ignored local validation artifacts, not project source. The temporary validation environment remains here because automatic cleanup was blocked by execution policy. The original working tree and its modified `results_nb_5.ipynb` are left intact.

## Included

- All 28 Python source files from `msri_screening/`, unchanged under `src/`.
- Original root Python files and utility modules under `archive/legacy/`.
- All original notebooks with outputs, attachments, and execution metadata removed.
- Packaging, synthetic example, tests, CI configuration, and documentation.

`SOURCE_MANIFEST.json` records source paths and SHA-256 checksums at export time, including the current working copy of `results_nb_5.ipynb`. Notebook source code is preserved; a notice is prepended. Original source attribution is retained.

## Excluded

Original images and derived templates; CSV predictions/results; models and pickle files; report dumps; caches; operating-system files; Git history. These remain in the original workspace. Historical source still contains machine-specific paths; the export is organized but its research workflows are not fully portable.

## Before making the new repository public

1. Choose a repository name; suggested: `retinal-template-screening`.
2. Add your author details, project context, and any publication reference you want displayed.
3. Choose a code license after confirming ownership. No license has been assigned by this reorganization.
4. Select the main experiment and reproduce it with documented splits before adding performance claims. Review historical code and paths for information you do not want public.
5. Run the documented checks in the new directory.
6. Initialize and commit there:

```sh
git init -b main
git add .
git commit -m "Organize retinal screening research project"
```

Create an empty GitHub repository, set its URL as `origin`, and push when ready. This export does not create a remote, commit, or publish anything.
