"""Validate Python syntax, notebook schema, and absence of embedded outputs."""
import ast
from pathlib import Path
import nbformat

root = Path(__file__).resolve().parents[1]
for folder in ("src", "examples", "tests", "scripts", "archive/legacy"):
    for file in (root / folder).rglob("*.py"):
        ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
notebooks = list(root.rglob("*.ipynb"))
for file in notebooks:
    notebook = nbformat.read(file, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        assert not cell.get("outputs"), file
        assert cell.get("execution_count") is None, file
        assert not cell.get("attachments"), file
print(f"Python syntax and {len(notebooks)} source-only notebooks validated.")
