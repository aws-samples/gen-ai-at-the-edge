"""Paths for the dev suite: a completed copy of the participant package, plus fixtures.

The copy holds the package exactly as shipped, with the modules that the Lab 1 and Lab 2
%%writefile cells produce. Tests never modify the participant package itself.
"""

import atexit
import json
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
PACKAGE = Path(os.environ.get("IDP_PACKAGE", DEV / "package")).resolve()
FIXTURES = DEV / "tests/fixtures"
INVOICES = PACKAGE / "labs/invoices"


def written_modules(labs: Path) -> dict[str, str]:
    """Return the files that the notebooks' %%writefile cells create, in run order."""
    modules = {}
    for notebook in sorted(labs.glob("Lab *.ipynb")):
        for cell in json.loads(notebook.read_text())["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] != "code" or not source.startswith("%%writefile"):
                continue
            head, _, body = source.partition("\n")
            args = shlex.split(head)[1:]
            name = Path(args[-1]).name
            body += "" if body.endswith("\n") else "\n"
            modules[name] = (modules.get(name, "") if "-a" in args else "") + body
    return modules


_scratch = Path(tempfile.mkdtemp(prefix="idp-suite-")).resolve()
atexit.register(shutil.rmtree, _scratch, True)
ROOT = _scratch / "idp-agents-workshop"
shutil.copytree(
    PACKAGE,
    ROOT,
    ignore=shutil.ignore_patterns(
        "outputs", ".state", "__pycache__", ".pytest_cache", "*.egg-info", ".venv"
    ),
)
for name, text in written_modules(PACKAGE / "labs").items():
    (ROOT / "localzone/app" / name).write_text(text)
os.environ["IDP_WORKSHOP"] = str(ROOT)  # Dev scripts resolve the same workspace.
for entry in (DEV, ROOT / "localzone", ROOT / "support"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
