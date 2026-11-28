# Repository review

Reviewed on 2026-11-28. Scope: Python source, notebook cell source, directory inventory, and packaging. Original experiments were not rerun against external datasets; stored outputs were not treated as verified results. The installed package is preserved unchanged in this organizational export.

## Strengths

- A real reusable package already separates datasets, detection, template generation, metrics, visualization, and ML.
- Experiments explore optic-disc and macula localization, constrained search, image-quality screening, and multiple datasets.
- The ML training path places SMOTE inside an imbalanced-learn pipeline used by cross-validation, avoiding oversampling the whole dataset before the split.

## Findings

| Priority | Location in original repository | Finding and consequence | Status in export |
| --- | --- | --- | --- |
| High | `msri_screening/template_creation/template_creation.py`, `TemplateCreationGridSearch.grid_create` | `completed_idx` is shared across the entire grid; once all indices have been used, the nested rejection loop cannot terminate. Invalid crops also consume indices. | Unresolved; do not launch an unrestricted grid search |
| High | `msri_screening/datasets/MESSIDOR_dataset.py`, `__getitem__` | `cv2.resize(...)` return value is discarded while landmark coordinates are scaled. Returned image and labels use different scales. | Unresolved |
| High | `msri_screening/ML/_piplines.py`, `build_gbm_pipelines` | CatBoost pipeline step is `clf` but its grid uses `classifier__...`; grid search will reject those parameters. | Unresolved |
| High | `results_nb_5.ipynb` | `actual_lst` is used before an active assignment in the main-results section; later cells use `Custom_dataset` without importing it. A fresh-kernel run cannot reproduce the displayed workflow as written. | Archived and labeled, outputs removed |
| Medium | `msri_screening/ML/__main__.py`, `train_evaluate_models` | Best-model selection uses held-out test F1 as a tie-breaker, allowing test results to influence selection. | Unresolved; select solely from CV before final evaluation |
| Medium | `msri_screening/models/_base_model.py`, `BaseDetection.detection` | SQDIFF modes select the minimum-score location but still return `res.max()` as confidence. Screening assumes larger scores are better. | Unresolved; synthetic tests verify location only |
| Medium | Dataset loaders | Absolute Windows/macOS paths prevent portable dataset access; several loaders have no Linux path branch. | Documented in data setup |
| Medium | Custom, DRIMD, Hospital loaders | Default `resize_shape=None` becomes `(None, None)`, which is truthy and is passed into PIL resizing. | Unresolved; pass an explicit valid resize tuple |
| Medium | `msri_screening/ML/_piplines.py` | LightGBM/CatBoost use GPU settings by default; all boosting libraries are imported eagerly. Some estimator seeds are hard-coded rather than using the argument. | Dependencies grouped in research extra; runtime behavior unchanged |
| Medium | `optimized_code.py` | Standalone alternative selects the lowest AP via ascending sort; its positional evaluation call binds the IoU threshold to `template_dir`. | Retained only in legacy archive |
| Medium | Notebook threshold sweeps | Several notebooks tune and report on the same labels. A separate validation/test protocol is needed before presenting benchmark claims. | No accuracy claims promoted to README |
| Low | Repository root | No README, dependency specification, ignore policy, or automated unit-test entry point was present; source, data-derived artifacts, and experiments were mixed. | Addressed with package layout, docs, extras, tests, and CI |

## Interpretation limits

MESSIDOR classification mode returns positive labels for every sample. Synthetic background negatives and real low-quality images represent different evaluation conditions. Accuracy from one condition should not be presented as evidence for the other. Matching confidence is a correlation score, not a calibrated probability.

The core smoke tests exercise exact localization of synthetic inserted patches, including SQDIFF location selection, and the combined detector with ROI disabled. They do not establish robustness on fundus images, ROI correctness, data-loader correctness, ML training correctness, or reproducibility of historical results.

## Suggested next engineering work

Fix the sampling termination and MESSIDOR resize defects with regression tests; add explicit dataset-path arguments; correct the CatBoost grid; remove test-based model selection; then promote one reproducible notebook into a supported tutorial. Keep scientific changes separate from this source-preserving reorganization.
