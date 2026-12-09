"""Lab 2 instructional and safety boundary regression checks."""

import json

from workshop import ROOT


def test_lab2_notebook_structure():
    path = ROOT / "labs/Lab 2 - Extract Validate and Export Invoice Data.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert index and cells[index - 1]["cell_type"] == "markdown"
        assert len("".join(cell["source"]).splitlines()) <= 15
    source = "\n".join("".join(cell["source"]) for cell in cells)
    for text in (
        "Agent(",
        "invoke_async(",
        "resolve_and_validate(",
        "finalize_export(",
        "open_vllm_model",
        "sha256_file(",
    ):
        assert text in source
    assert "select_fields(" not in source
