# Retinal Landmark Localization & Image Screening

A computer-vision research project that locates the **optic disc and macula** in fundus images using template matching, then explores landmark geometry and image features for image-quality screening.

The project demonstrates template construction, region-of-interest search, localization evaluation, rule-based screening, and classical machine-learning experiments. It contains work involving IDRiD, MESSIDOR, DRIMDB, and custom datasets.

**Status:** organized research code with a tested synthetic localization example. Historical experiments require external data and have known issues documented in [the review](docs/REVIEW.md). No retinal performance numbers have been independently reproduced in this export. This is research software, not a validated clinical system.

## Quickstart

Use Python 3.12 or 3.13. From this repository's root:

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt, `.\.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then:

```sh
python -m pip install -e ".[dev]"
python examples/synthetic_detection.py
python -m pytest
python scripts/check_repository.py
```

The example inserts two random RGB patches into a synthetic image and recovers their known centers using the existing detector. It downloads no data and measures software behavior, not clinical accuracy. ROI is disabled because the synthetic scene has no retinal anatomy.

## Method

```mermaid
flowchart LR
    A[RGB fundus image] --> B[Optic disc template matching]
    B --> C[Optional macula search region]
    C --> D[Macula template matching]
    D --> E[Landmark scores and positions]
    E --> F[Geometric screening rules]
    E --> G[Feature extraction and ML experiments]
```

Images and templates are RGB arrays. Positions use `(x, y)` coordinates. Template size and screening thresholds depend on image scale; historical experiments commonly use 1280 by 1280 images. Matching scores are not calibrated probabilities.

## Repository map

| Location | Purpose |
| --- | --- |
| `src/msri_screening/` | Existing reusable package; original public import names retained |
| `examples/` | Dataset-free runnable introduction |
| `notebooks/` | Dataset-free walkthrough with known landmark positions |
| `tests/` | Synthetic localization checks |
| `archive/notebooks/` | All historical notebooks, stripped of outputs and attachments |
| `archive/legacy/` | Older modules and experiment scripts, separate from the installed package |
| `data/` | Ignored local datasets; setup notes only are tracked |
| `artifacts/` | Ignored local templates, models, predictions, and reports |
| `docs/` | Review, provenance, notebook index, and publication instructions |

## Working with research data

Install optional dependencies with `python -m pip install -e ".[research,dev]"`. See [data setup](data/README.md) before adapting the historical experiments. Dataset files, retinal templates, prediction tables, saved models, and notebook outputs are intentionally absent from this export.

Start with the [notebook index](docs/NOTEBOOK_INDEX.md) for the research history. Archived notebooks retain their original code and machine-specific paths; they are not an executable tutorial. The package is copied without algorithm changes so that reorganization is not mistaken for a scientific correction.

## Review and contribution

Read [known issues](docs/REVIEW.md), [contribution instructions](CONTRIBUTING.md), and [migration notes](docs/MIGRATION.md). The package's import name remains `msri_screening`; its installation name is `retinal-template-screening`.

License selection and author/publication details are pending the repository owner's decision. No new license or ownership claim has been inferred. Existing source attribution is preserved.
