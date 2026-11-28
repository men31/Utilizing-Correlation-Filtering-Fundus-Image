# Research archive

`notebooks/` preserves every original notebook's cell source, including unfinished experiments. Outputs, execution counts, attachments, and original metadata were removed. `legacy/` preserves the older root-level Python modules and `utils/` imports together. These files are not installed as part of the package and are not collected by pytest.

Historical notebooks assume the original working directory and external datasets. To investigate one locally, configure its data/template paths, make the needed legacy modules available, and restart the kernel before running from the beginning. Do not add parent-repository paths to the new package or treat execution from a previously populated kernel as reproducibility evidence.

See `docs/NOTEBOOK_INDEX.md` for topics and `docs/REVIEW.md` for observed problems. No notebook has been designated the final research result without the owner's confirmation.
