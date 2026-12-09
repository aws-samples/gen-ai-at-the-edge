"""Provisioned readiness and the bounded notebook test gate."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pytest

from idp_agents import compatibility
from workshop import ROOT

_spec = importlib.util.spec_from_file_location(
    "preflight", ROOT / "support/scripts/preflight.py"
)
preflight = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preflight)
KERNEL_SELECTION = {
    "MultiKernelManager": {"default_kernel_name": "idp-agents"},
    "KernelSpecManager": {
        "default_kernel_name": "idp-agents",
        "allowed_kernelspecs": ["idp-agents"],
        "ensure_native_kernel": False,
    },
}


@pytest.mark.parametrize("lab", range(1, 5))
@pytest.mark.parametrize("exit_codes", [(0, 0), (1, 0), (0, 1)])
def test_every_lab_stops_setup_after_a_failed_install(lab, exit_codes):
    from IPython.core.inputtransformer2 import TransformerManager

    book = json.loads(next((ROOT / "labs").glob(f"Lab {lab}*.ipynb")).read_text())
    first = next(
        "".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"
    )
    installation = first.split("from pathlib import Path", 1)[0]
    scope, calls = {}, []

    def pip_magic(name, command):
        assert name == "pip"
        scope["_exit_code"] = exit_codes[len(calls)]
        calls.append(command)

    scope["get_ipython"] = lambda: SimpleNamespace(run_line_magic=pip_magic)
    transformed = TransformerManager().transform_cell(installation)
    transformed += "\nreached_initialization = True\n"
    if all(code == 0 for code in exit_codes):
        exec(transformed, scope)
        assert scope["reached_initialization"]
        assert len(calls) == 2
    else:
        with pytest.raises(AssertionError, match="installation failed. Stop here."):
            exec(transformed, scope)
        assert "reached_initialization" not in scope
        assert len(calls) == (1 if exit_codes[0] else 2)


def test_workspace_preparation_preserves_results_and_satisfies_lab1_paths(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "workshop files"
    script = workspace / "support/scripts/bootstrap_sagemaker.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "support/scripts/bootstrap_sagemaker.sh", script)
    shutil.copyfile(
        ROOT / "support/scripts/preflight.py", script.parent / "preflight.py"
    )
    (workspace / "labs").mkdir()
    (workspace / "pyproject.toml").touch()
    book = json.loads(next((ROOT / "labs").glob("Lab 1*.ipynb")).read_text())
    startup = next(
        "".join(c["source"])
        for c in book["cells"]
        if c["cell_type"] == "code"
        and "enable_notebook_feedback(1)" in "".join(c["source"])
    )
    paths = (
        "from pathlib import Path\nROOT = "
        + startup.split("ROOT = ", 1)[1].split("sys.path.insert", 1)[0]
    )
    monkeypatch.chdir(workspace / "labs")
    assert not (workspace / "outputs").exists()
    scope = {}
    exec(paths, scope)
    assert scope["OUTPUTS"].is_dir()
    kernel_dir = tmp_path / "jupyter/kernels/idp-agents"
    kernel_dir.mkdir(parents=True)
    configuration = tmp_path / "jupyter/jupyter_server_config.json"
    configuration.write_text(json.dumps(KERNEL_SELECTION))
    original_configuration = configuration.read_bytes()
    engine = tmp_path / "bin/tesseract"
    engine.parent.mkdir()
    engine.write_text("#!/bin/sh\nprintf '%s\\n' eng osd\n")
    engine.chmod(0o755)
    kernel = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "IDP agents (Python 3.12)",
        "language": "python",
        "env": {
            "PYTHONPATH": ":".join(sys.path),
            "PATH": f"{engine.parent}:/usr/bin:/bin",
            "PYTHONOPTIMIZE": "1",
        },
    }
    kernel_path = kernel_dir / "kernel.json"
    kernel_path.write_text(json.dumps(kernel))
    original_kernel = kernel_path.read_bytes()
    environment = {
        "PATH": "/usr/bin:/bin",
        "IDP_PYTHON": sys.executable,
        "PYTHONPATH": ":".join(sys.path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "JUPYTER_PATH": str(kernel_dir.parents[1]),
        "JUPYTER_DATA_DIR": str(tmp_path / "frontend-data"),
        "JUPYTER_CONFIG_DIR": str(configuration.parent),
    }
    for attempt in (1, 2):
        result = subprocess.run(
            ["bash", str(script), "--prepare-workspace"],
            env=environment,
            capture_output=True,
            text=True,
            timeout=40,
        )
        assert result.returncode == 0, result.stderr
        assert (
            "Workshop kernel selection, dependencies and OCR verified." in result.stdout
        )
        assert kernel_path.read_bytes() == original_kernel
        assert configuration.read_bytes() == original_configuration
        extension = tmp_path / "frontend-data/labextensions/ipylab"
        assert (
            json.loads((extension / "package.json").read_text())["version"] == "1.1.0"
        )
        assert list((extension / "static").glob("remoteEntry.*.js"))
        scope = {}
        exec(paths, scope)
        assert scope["ROOT"] == workspace
        assert scope["OUTPUTS"] == workspace / "outputs"
        assert not (workspace / ".venv").exists()
        evidence = workspace / "outputs/existing-evidence.json"
        if attempt == 1:
            evidence.write_text('{"preserve": true}')
        else:
            assert evidence.read_text() == '{"preserve": true}'
    engine.write_text("#!/bin/sh\nprintf '%s\\n' eng\n")
    result = subprocess.run(
        ["bash", str(script), "--prepare-workspace"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode != 0
    assert "NOT READY" in result.stderr
    assert "READY:" not in result.stdout
    engine.write_text("#!/bin/sh\nprintf '%s\\n' eng osd\n")
    kernel["argv"][0] = "/missing/assigned-python"
    kernel["env"]["IDP_INFERENCE_PARAMETER"] = "do-not-display-assignment"
    kernel_path.write_text(json.dumps(kernel))
    result = subprocess.run(
        ["bash", str(script), "--prepare-workspace"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "NOT READY" in result.stderr
    assert "READY: Workshop results directory prepared." not in result.stdout
    assert "do-not-display-assignment" not in result.stdout + result.stderr
    assert evidence.read_text() == '{"preserve": true}'
    assert not (workspace / ".venv").exists()


def test_dependency_verification_uses_assigned_kernel_and_environment(
    tmp_path, monkeypatch
):
    from jupyter_client.kernelspec import KernelSpecManager

    (tmp_path / "jupyter_server_config.json").write_text(json.dumps(KERNEL_SELECTION))
    monkeypatch.setenv("JUPYTER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        KernelSpecManager, "find_kernel_specs", lambda self: {"idp-agents": "/unused"}
    )
    assigned_python = tmp_path / "assigned python"
    assigned_python.symlink_to(sys.executable)
    kernel = SimpleNamespace(
        argv=[str(assigned_python), "-m", "ipykernel_launcher"],
        env={"IDP_INFERENCE_PARAMETER": "assigned-parameter"},
    )
    names, calls = [], []

    def get_kernel_spec(self, name):
        names.append(name)
        return kernel

    def run(command, **kwargs):
        calls.append((command, kwargs))

    monkeypatch.setattr(KernelSpecManager, "get_kernel_spec", get_kernel_spec)
    monkeypatch.setattr(preflight.subprocess, "run", run)
    preflight.verify_workshop_kernel()
    command, options = calls[0]
    assert names == ["idp-agents"]
    assert command[:2] == [str(assigned_python), "-c"]
    assert "verify_workshop_dependencies()" in command[2]
    assert "sys.version_info[:2] != (3, 12)" in command[2]
    assert "'eng', 'osd'" in command[2] and "timeout=10" in command[2]
    assert command[3] == str(ROOT / "support")
    assert options["env"]["IDP_INFERENCE_PARAMETER"] == "assigned-parameter"
    assert options["check"] is True and options["timeout"] == 30
    assert options["capture_output"] is True and "shell" not in options


@pytest.mark.parametrize("failure", ["dependencies", "timeout"])
def test_assigned_kernel_check_propagates_failures(tmp_path, monkeypatch, failure):
    from jupyter_client.kernelspec import KernelSpecManager

    (tmp_path / "jupyter_server_config.json").write_text(json.dumps(KERNEL_SELECTION))
    monkeypatch.setenv("JUPYTER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        KernelSpecManager, "find_kernel_specs", lambda self: {"idp-agents": "/unused"}
    )
    monkeypatch.setattr(
        KernelSpecManager,
        "get_kernel_spec",
        lambda self, name: SimpleNamespace(argv=[sys.executable], env={}),
    )
    error = (
        subprocess.CalledProcessError(1, [], stderr="Incompatible dependencies")
        if failure == "dependencies"
        else subprocess.TimeoutExpired([], 30)
    )

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(preflight.subprocess, "run", fail)
    with pytest.raises(type(error)):
        preflight.verify_workshop_kernel()


@pytest.mark.parametrize("problem", ["glue_default", "glue_allowed", "native_kernel"])
def test_kernel_readiness_rejects_other_kernel_choices(tmp_path, monkeypatch, problem):
    configuration = json.loads(json.dumps(KERNEL_SELECTION))
    if problem == "glue_default":
        configuration["MultiKernelManager"]["default_kernel_name"] = "glue_pyspark"
    elif problem == "glue_allowed":
        configuration["KernelSpecManager"]["allowed_kernelspecs"].append("glue_pyspark")
    else:
        configuration["KernelSpecManager"]["ensure_native_kernel"] = True
    (tmp_path / "jupyter_server_config.json").write_text(json.dumps(configuration))
    monkeypatch.setenv("JUPYTER_CONFIG_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="offer only the idp-agents kernel"):
        preflight.verify_workshop_kernel()


@pytest.mark.parametrize("languages", ["eng\n", "eng\nosd\n"])
def test_ocr_readiness_requires_orientation_data(monkeypatch, languages):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/assigned/tesseract")
    monkeypatch.setattr(
        preflight.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=languages),
    )
    report = preflight.inspect_environment(require_ocr=True)
    assert report["checks"]["tesseract_english_data_installed"] is True
    assert report["checks"]["tesseract_orientation_data_installed"] is (
        "osd" in languages.splitlines()
    )
    assert "tesseract_orientation_data_installed" in report["mandatory_checks"]


@pytest.mark.parametrize("problem", ["unknown_option", "output_file"])
def test_workspace_preparation_rejects_invalid_input_without_overwriting(
    tmp_path, problem
):
    script = tmp_path / "support/scripts/bootstrap_sagemaker.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "support/scripts/bootstrap_sagemaker.sh", script)
    output = tmp_path / "outputs"
    output.write_text("preserve this file")
    option = "--unknown" if problem == "unknown_option" else "--prepare-workspace"
    result = subprocess.run(
        ["bash", str(script), option],
        env={"PATH": "/usr/bin:/bin", "IDP_PYTHON": "/must-not-run"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert output.read_text() == "preserve this file"
    assert not (tmp_path / ".venv").exists()


def test_inference_helper_loads_in_fresh_process_from_labs():
    source = """
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "support"))
from idp_agents.inference_connection import _module, load_connection, verify_connection

helper = _module()
assert Path(helper.__file__).resolve() == root / "localzone/app/idp_inference.py"
assert callable(helper.load_connection) and callable(helper.verify_connection)
assert callable(load_connection) and callable(verify_connection)
paths = sys.path.copy()
assert _module() is helper
assert sys.path == paths
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", source, str(ROOT)],
        cwd=ROOT / "labs",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lab1_startup_loads_newly_installed_source_without_a_restart(tmp_path):
    workspace = tmp_path / "workshop"
    labs = workspace / "labs"
    labs.mkdir(parents=True)
    package = workspace / "support/idp_agents"
    package.mkdir(parents=True)
    for name in ("__init__.py", "progress.py"):
        shutil.copyfile(ROOT / "support/idp_agents" / name, package / name)
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    book = json.loads(next((ROOT / "labs").glob("Lab 1*.ipynb")).read_text())
    startup = next(
        "".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"
    )
    initialization = (
        "from pathlib import Path"
        + startup.split("from pathlib import Path", 1)[1].split("lab_feedback = ", 1)[0]
    )
    source = """
import importlib.util
import site
import sys
from pathlib import Path

workspace = Path(sys.argv[1])
site_packages = Path(sys.argv[2])
site.addsitedir(str(site_packages))
assert importlib.util.find_spec("idp_agents") is None
# An editable install writes its path entry after the kernel has started.
(site_packages / "idp_agents.pth").write_text(str(workspace / "support") + "\\n")
assert importlib.util.find_spec("idp_agents") is None
exec(sys.argv[3])
import idp_agents.progress

assert ROOT == workspace
assert OUTPUTS.is_dir()
assert Path(idp_agents.progress.__file__) == workspace / "support/idp_agents/progress.py"
assert callable(enable_notebook_feedback)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",  # Isolate the fixture from a preinstalled workshop package.
            "-c",
            source,
            str(workspace),
            str(site_packages),
            initialization,
        ],
        cwd=labs,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_studio_lock_covers_declared_build_requirements():
    from packaging.requirements import Requirement

    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lock = (ROOT / "support/studio-requirements.lock").read_text()
    for item in configuration["build-system"]["requires"]:
        requirement = Requirement(item)
        match = re.search(
            rf"(?m)^{re.escape(requirement.name)}==([^\s\\]+) \\\n"
            r"\s+--hash=sha256:[a-f0-9]{64}",
            lock,
        )
        assert match is not None, f"Missing hash-pinned build requirement: {item}"
        assert requirement.specifier.contains(match.group(1))


@pytest.mark.parametrize(
    ("package", "installed"),
    [
        ("strands-agents", None),
        ("strands-agents", "1.55.1"),
        ("setuptools", None),
        ("setuptools", "68.0.0"),
        ("pdfplumber", None),
        ("pypdfium2", "5.12.0"),
    ],
)
def test_readiness_fails_for_unavailable_dependency(monkeypatch, package, installed):
    installed_version = compatibility.version

    def version(name):
        if name == package:
            if installed is None:
                raise PackageNotFoundError(name)
            return installed
        return installed_version(name)

    monkeypatch.setattr(compatibility, "version", version)
    with pytest.raises(RuntimeError, match=f"restart the JupyterLab space.*{package}"):
        compatibility.verify_workshop_dependencies()


def test_readiness_only_reads_installed_metadata(monkeypatch):
    assert not hasattr(compatibility, "subprocess")  # Readiness cannot run a process.
    packages = compatibility.verify_workshop_dependencies()
    assert packages["strands-agents"] == "1.69.0"
    assert all(
        name in packages
        for name in ("pytest", "ipykernel", "boto3", "setuptools", "pdfplumber")
    )
