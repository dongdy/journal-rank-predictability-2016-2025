"""Execute code cells in the public notebook as a lightweight CI smoke test."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "rank_forecasting_companion.ipynb"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if notebook.get("nbformat") != 4:
        raise AssertionError("Expected notebook format 4")
    namespace: dict = {"__name__": "__notebook_smoke__"}
    old_cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        for index, cell in enumerate(notebook.get("cells", []), start=1):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            exec(compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)
    finally:
        os.chdir(old_cwd)
    print(f"PASS: executed all code cells in {NOTEBOOK.name}")


if __name__ == "__main__":
    main()
