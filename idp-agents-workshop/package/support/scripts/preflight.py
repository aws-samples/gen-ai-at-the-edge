"""Read-only SageMaker AI JupyterLab / local preflight. No endpoint requests by default."""

from __future__ import annotations
import argparse
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import sys

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = (
    "pydantic",
    "pdfplumber",
    "pypdfium2",
    "Pillow",
    "pytesseract",
    "boto3",
    "pytest",
    "nbformat",
    "nbclient",
    "ipykernel",
    "reportlab",
)


def verify_workshop_kernel() -> None:
    """Check provisioned kernel selection, dependencies and OCR without changes."""
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_core.paths import jupyter_config_dir

    config = json.loads(
        (Path(jupyter_config_dir()) / "jupyter_server_config.json").read_text()
    )
    selection = config.get("KernelSpecManager", {})
    if (
        config.get("MultiKernelManager", {}).get("default_kernel_name") != "idp-agents"
        or selection.get("allowed_kernelspecs") != ["idp-agents"]
        or selection.get("ensure_native_kernel") is not False
    ):
        raise ValueError(
            "JupyterLab must default to and offer only the idp-agents kernel"
        )
    manager = KernelSpecManager(
        allowed_kernelspecs=selection["allowed_kernelspecs"],
        ensure_native_kernel=selection["ensure_native_kernel"],
    )
    if set(manager.find_kernel_specs()) != {"idp-agents"}:
        raise ValueError("The idp-agents kernel is unavailable")
    kernel = manager.get_kernel_spec("idp-agents")
    python = Path(kernel.argv[0])
    if (
        not python.is_absolute()
        or not python.is_file()
        or not os.access(python, os.X_OK)
    ):
        raise ValueError(
            "The idp-agents kernel must use an existing absolute Python path"
        )
    source = (
        "import sys\n"
        "if sys.version_info[:2] != (3, 12):\n"
        "    raise RuntimeError('The kernel requires Python 3.12')\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from idp_agents.compatibility import verify_workshop_dependencies\n"
        "verify_workshop_dependencies()\n"
        "import shutil, subprocess\n"
        "engine = shutil.which('tesseract')\n"
        "if not engine:\n"
        "    raise RuntimeError('Tesseract is unavailable')\n"
        "languages = subprocess.run([engine, '--list-langs'], check=True,\n"
        "    capture_output=True, text=True, timeout=10).stdout.splitlines()\n"
        "if not {'eng', 'osd'} <= set(languages):\n"
        "    raise RuntimeError('OCR requires eng and osd data')\n"
    )
    # Execute the trusted provisioned kernel interpreter with fixed code and no shell.
    subprocess.run(  # nosec B603
        [str(python), "-c", source, str(ROOT / "support")],
        env={**os.environ, **kernel.env},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )


def inspect_environment(require_ocr: bool = False, require_live: bool = False) -> dict:
    packages = {}
    for item in REQUIRED + (
        ("strands-agents", "openai", "httpx") if require_live else ()
    ):
        try:
            packages[item] = metadata.version(item)
        except metadata.PackageNotFoundError:
            packages[item] = None
    tesseract = shutil.which("tesseract")
    checks = {
        "python_3_11_or_later": sys.version_info >= (3, 11),
        "editable_package_importable": importlib.util.find_spec("idp_agents")
        is not None,
        "all_required_python_packages": all(packages.get(x) for x in REQUIRED),
        "four_notebooks_present": len(list((ROOT / "labs").glob("Lab [1-4]*.ipynb")))
        == 4,
        "workshop_invoices_present": all(
            (ROOT / "labs/invoices" / x).is_file()
            for x in ("invoice-ocr.pdf", "invoice-hitl.pdf")
        ),
        "tesseract_binary_installed": tesseract is not None,
        "tesseract_english_data_installed": False,
        "tesseract_orientation_data_installed": False,
    }
    if checks["tesseract_binary_installed"]:
        # Run the installed binary with fixed arguments and no shell.
        result = subprocess.run(
            [tesseract, "--list-langs"], capture_output=True, text=True, timeout=10
        )  # nosec B603
        checks["tesseract_english_data_installed"] = (
            result.returncode == 0 and "eng" in result.stdout.splitlines()
        )
        checks["tesseract_orientation_data_installed"] = (
            result.returncode == 0 and "osd" in result.stdout.splitlines()
        )
    if require_live:
        checks["live_python_packages_present"] = all(
            packages.get(x) for x in ("strands-agents", "openai", "httpx")
        )
        try:
            from idp_agents.inference_connection import load_connection

            connection = load_connection()
            checks["live_model_configuration_present"] = bool(
                connection.model_id and connection.base_url
            )
            checks["model_url_policy_passed"] = connection.base_url.startswith(
                "http://"
            ) and callable(connection.read_token)
        except (ImportError, RuntimeError, ValueError, AttributeError, TypeError):
            checks["live_model_configuration_present"] = False
            checks["model_url_policy_passed"] = False
    hard = [
        "python_3_11_or_later",
        "editable_package_importable",
        "all_required_python_packages",
        "four_notebooks_present",
        "workshop_invoices_present",
    ]
    if require_ocr:
        hard += [
            "tesseract_binary_installed",
            "tesseract_english_data_installed",
            "tesseract_orientation_data_installed",
        ]
    if require_live:
        hard += [
            "live_python_packages_present",
            "live_model_configuration_present",
            "model_url_policy_passed",
        ]
    return {
        "workspace_root": str(ROOT),
        "python_executable": sys.executable,
        "packages": packages,
        "checks": checks,
        "mandatory_checks": hard,
        "ready": all(checks.get(x) is True for x in hard),
        "note": "Read-only checks. No live model invocation, IAM policy audit or application deployment.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require-ocr", action="store_true")
    parser.add_argument("--require-live", action="store_true")
    parser.add_argument("--verify-workshop-kernel", action="store_true")
    args = parser.parse_args()
    if args.verify_workshop_kernel:
        try:
            verify_workshop_kernel()
        except (
            ImportError,
            LookupError,
            OSError,
            ValueError,
            subprocess.SubprocessError,
        ):
            print(
                "NOT READY: Cannot verify workshop kernel selection, dependencies or OCR. "
                "Stop and restart the JupyterLab space so that its lifecycle "
                "configuration repairs the environment.",
                file=sys.stderr,
            )
            sys.exit(1)
        print("READY: Workshop kernel selection, dependencies and OCR verified.")
        sys.exit(0)
    result = inspect_environment(args.require_ocr, args.require_live)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ready"] else 1)
