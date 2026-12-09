"""Format complete Python cells in all four labs and participant modules with Black.

Run after installing the workshop extras: python scripts/format_lab1_black.py
It formats the workshop notebooks and the reference solutions kept in this dev folder.
Short incremental %%writefile cells are source fragments, not standalone Python.
Those cells are deliberately left unchanged to preserve their teaching order.
The complete solution modules are formatted as whole files.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import black
import nbformat

DEV = Path(__file__).resolve().parents[1]
ROOT = Path(
    os.environ.get("IDP_WORKSHOP", DEV.parent / "idp-agents-workshop")
).resolve()
NOTEBOOK = ROOT / "labs" / "Lab 1 - Build Test and Package the Planning Agent.ipynb"
MODULES = ("lab1_tools.py", "lab1_agent.py", "lab1_planning.py", "lab2_extraction.py")
MODE = black.FileMode(line_length=88)


def format_notebook(check: bool = False, *, path: Path = NOTEBOOK) -> tuple[int, int]:
    book = nbformat.read(path, as_version=4)
    changed = 0
    skipped = 0
    for cell in book.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        if source.lstrip().startswith(("%%", "!")):
            skipped += 1
            continue
        # ponytail: line magics use comment placeholders, avoiding a new dependency.
        magics = {
            f"# idp_magic_{index}": line
            for index, line in enumerate(source.splitlines())
            if line.lstrip().startswith("%")
        }
        python_source = source
        for marker, line in magics.items():
            python_source = python_source.replace(line, marker)
        try:
            formatted = black.format_str(python_source, mode=MODE).rstrip("\n")
        except (SyntaxError, ValueError, black.InvalidInput):
            skipped += 1
            continue
        for marker, line in magics.items():
            formatted = formatted.replace(marker, line)
        if len(formatted.splitlines()) > 15:
            skipped += 1
            continue
        if source.rstrip("\n") != formatted:
            changed += 1
            if not check:
                cell.source = formatted
    if changed and not check:
        nbformat.write(book, path)
    return changed, skipped


def format_modules(check: bool = False) -> tuple[int, int]:
    changed = 0
    absent = 0
    for name in MODULES:
        path = DEV / "solutions" / name
        if not path.exists():
            absent += 1
            continue
        source = path.read_text()
        formatted = black.format_str(source, mode=MODE)
        if formatted != source:
            changed += 1
            if not check:
                path.write_text(formatted)
    return changed, absent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = [
        format_notebook(check=args.check, path=path)
        for path in sorted((ROOT / "labs").glob("Lab [1-4]*.ipynb"))
    ]
    cells = sum(result[0] for result in results)
    skipped = sum(result[1] for result in results)
    modules, absent = format_modules(check=args.check)
    print(
        f"Notebook cells needing formatting: {cells}; skipped fragments/magics/over-limit: {skipped}"
    )
    print(
        f"Participant modules needing formatting: {modules}; missing modules: {absent}"
    )
    if args.check and (cells or modules):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
