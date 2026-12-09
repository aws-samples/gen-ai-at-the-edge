#!/usr/bin/env bash
# Prepare the workshop workspace. The JupyterLab lifecycle configuration installs the
# hash-locked Python environment and the idp-agents kernel, then runs this script.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if [[ "$#" -ne 1 || "$1" != "--prepare-workspace" ]]; then
  printf 'Usage: bash support/scripts/bootstrap_sagemaker.sh --prepare-workspace\n' >&2
  exit 2
fi
mkdir -p "$ROOT/outputs"
PYTHON_BIN="${IDP_PYTHON:-python3}"
"$PYTHON_BIN" support/scripts/preflight.py --verify-workshop-kernel
KERNEL_PYTHON="$("$PYTHON_BIN" -c 'from jupyter_client.kernelspec import KernelSpecManager; print(KernelSpecManager().get_kernel_spec("idp-agents").argv[0])')"
# Register the pinned ipylab frontend that the notebooks use for navigation.
"$KERNEL_PYTHON" - <<'PY'
import shutil
import sys
from pathlib import Path
from jupyter_core.paths import jupyter_data_dir

source = Path(sys.prefix) / "share/jupyter/labextensions/ipylab"
if not (source / "package.json").is_file():
    raise RuntimeError("The pinned ipylab frontend is missing. Restart the JupyterLab space.")
destination = Path(jupyter_data_dir()) / "labextensions/ipylab"
if source.resolve() != destination.resolve():
    shutil.copytree(source, destination, dirs_exist_ok=True)
print("READY: Notebook navigation frontend registered. Reload JupyterLab.")
PY
printf 'READY: Workshop results directory prepared.\n'
