# Validation record

Validated on 2026-11-28 with Windows and Python 3.13.14 in an isolated virtual environment.

- Editable installation with the dev extra: passed.
- Distributable Python wheel build: passed.
- Synthetic detector tests: 3 passed.
- Standalone synthetic example: both known centers recovered.
- New synthetic notebook: code cells executed successfully in a fresh namespace.
- Python syntax and all 20 notebook schemas: passed; no embedded outputs or attachments.
- Source provenance: all 62 original artifacts matched export-time hashes; all copied Python files and historical notebook cell sources preserved.

## Tested core dependencies

- numpy: 2.5.5
- opencv-python: 5.1.0.95
- pandas: 3.1.1
- scikit-image: 0.26.0
- pytest: 9.2.0
- nbformat: 5.11.1

Research extras, archived notebook execution, real-image accuracy, and GitHub-hosted CI were not validated. Package dependency declarations are not a reproducible lockfile.
