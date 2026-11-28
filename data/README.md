# Local data setup

No image datasets or labels are distributed here. Obtain the datasets separately under their applicable access terms. Keep local copies in this ignored directory or another private location.

Current loaders are historical research interfaces:

| Loader | Expected inputs / limitation |
| --- | --- |
| `IDRiD_dataset` | Localization images and OD/fovea CSVs with `Image No`, `X - Coordinate`, `Y - Coordinate`; paths are hard-coded in the source |
| `MESSIDOR_dataset` | Image directory and custom CSV: filename in the first column, plus `fovea_x`, `fovea_y`, `OD_diameter`; paths are hard-coded |
| `Custom_dataset`, `DRIMD_dataset` | `positive/` and `negative/` image folders at hard-coded paths |
| `Hospital_dataset` | Explicit `img_dir` containing `positive/` and `negative/` folders |

The package does not yet provide a common dataset-root configuration. Adapt these loaders locally or contribute explicit path parameters before rerunning the research notebooks. Preserve the original annotation schema and document what positive/negative labels mean. MESSIDOR `task="classify"` returns a constant positive label; it does not itself supply a two-class quality benchmark.

Templates must be generated or supplied separately. The original project references `od_200_300_sampling_20.png` and `m_200_200_sampling_35.png`; these are not included. Template generation currently has a sampling-exhaustion issue described in the review.
