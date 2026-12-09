"""Check the installed workshop dependencies. Never fabricate results for unavailable services."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib


def verify_workshop_dependencies() -> dict:
    """Read installed versions only; installation belongs to provisioning."""
    try:
        from packaging.requirements import Requirement
    except ImportError as exc:
        raise RuntimeError(
            "Workshop dependencies are unavailable. Stop and restart the JupyterLab "
            "space so that its lifecycle configuration reinstalls them."
        ) from exc

    configuration = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    )
    project = configuration["project"]
    requirements = (
        configuration["build-system"]["requires"]
        + project["dependencies"]
        + project["optional-dependencies"]["studio"]
    )
    packages, problems = {}, []
    for item in requirements:
        requirement = Requirement(item)
        try:
            installed = version(requirement.name)
        except PackageNotFoundError:
            problems.append(f"{requirement.name} is missing")
            continue
        packages[requirement.name] = installed
        if not requirement.specifier.contains(installed):
            problems.append(f"{requirement.name} {installed} does not satisfy {item}")
    if problems:
        raise RuntimeError(
            "Stop and restart the JupyterLab space so that its lifecycle configuration "
            "reinstalls the workshop dependencies. " + ". ".join(problems)
        )
    return packages


def inspect_local_packages() -> dict:
    result = {}
    for package in [
        "strands-agents",
        "pydantic",
        "pdfplumber",
        "pypdfium2",
        "openai",
        "boto3",
    ]:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result
