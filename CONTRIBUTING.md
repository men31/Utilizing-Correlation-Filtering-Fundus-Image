# Contributing

Install `python -m pip install -e ".[dev]"` and run `python -m pytest` plus `python scripts/check_repository.py` before proposing a change. Research modules additionally require the `research` extra.

Keep reusable code under `src/msri_screening/`. Use small synthetic fixtures to test numerical behavior without redistributing dataset images. Do not treat historical files named `test_*.py` as unit tests: they are experiments under `archive/legacy/`.

For algorithm changes, describe the bug or hypothesis, coordinate conventions, data split, random seed, and validation evidence. Keep test data separate from template selection, threshold tuning, and model selection. Fixes to historical behavior should be explicit and accompanied by focused regression tests.

Clear notebook outputs before committing. Keep local datasets, trained models, and patient-level results under ignored `data/` or `artifacts/` directories. Dataset-specific dependencies and rights are separate from the code license, which the owner has not selected yet.
