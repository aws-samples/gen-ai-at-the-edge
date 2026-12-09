"""Write the participant package's THIRD-PARTY-LICENSES from the pinned locks.

Usage: python third_party_licenses.py
Reads each package's license from its PyPI or conda-forge metadata. Review the output
before a release: metadata is what the publisher declares, not a legal review.
"""

import json
import re
import urllib.request
from pathlib import Path

DEV = Path(__file__).resolve().parent.parent
PACKAGE = DEV / "package"
LOCKS = {
    "gpu": DEV / "infra/gpu/requirements-gpu.lock",
    "runtime": DEV / "infra/locks/runtime.lock",
    "studio": DEV / "infra/locks/studio.lock",
}
ARTIFACTS = DEV / "infra/locks/runtime-artifacts.txt"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CONDA = re.compile(r"https://conda\.anaconda\.org/conda-forge/[\w-]+/(.+)\.conda")

HEADER = f"""THIRD-PARTY SOFTWARE NOTICES

The workshop installs the components below from their public sources. Each component
remains under its own license, which its project page or license link provides. The
licenses below are those that each publisher declares in its package metadata.

MODEL
Qwen/Qwen3.5-9B, revision {MODEL_REVISION}
  Apache-2.0  https://huggingface.co/Qwen/Qwen3.5-9B/blob/{MODEL_REVISION}/LICENSE
"""
SECTIONS = (
    (
        "gpu",
        "GPU INSTANCE (vLLM and its Python packages)\n"
        "The nvidia-* packages are NVIDIA software under the NVIDIA license terms on "
        "their project pages.",
    ),
    ("runtime", "APPLICATION INSTANCE (Python packages)"),
    (
        "conda",
        "APPLICATION INSTANCE (OCR engine and libraries from conda-forge)\n"
        "micromamba 2.4.0\n"
        "  BSD-3-Clause  https://github.com/mamba-org/micromamba-releases",
    ),
    (
        "studio",
        "SAGEMAKER AI JUPYTERLAB (Python packages not listed above)\n"
        "Python 3.12 and Tesseract 5.5.1 come from conda-forge, with the libraries that "
        "conda-forge resolves at install time.\n"
        "python 3.12\n  PSF-2.0  https://anaconda.org/conda-forge/python\n"
        "tesseract 5.5.1\n  Apache-2.0  https://anaconda.org/conda-forge/tesseract",
    ),
)


def fetch(url):
    # B310: every URL is built from the fixed https://pypi.org or api.anaconda.org hosts.
    with urllib.request.urlopen(url, timeout=30) as response:  # nosec B310
        return json.load(response)


def pinned(lock):
    return re.findall(r"^([A-Za-z0-9._-]+)==(\S+)", lock.read_text(), re.M)


def pypi_license(name, version):
    info = fetch(f"https://pypi.org/pypi/{name}/{version}/json")["info"]
    declared = (info.get("license_expression") or info.get("license") or "").strip()
    if declared and "\n" not in declared and len(declared) <= 80:
        return declared
    # Some publishers paste the full license text. Its first line usually names it.
    first = declared.split("\n", 1)[0].strip()
    if "licen" in first.lower() and len(first) <= 80:
        return first
    classifiers = [
        c.split(" :: ")[-1] for c in info["classifiers"] if c.startswith("License ::")
    ]
    return ", ".join(classifiers) or "See the project page"


def conda_entries():
    entries = []
    for url in CONDA.findall(ARTIFACTS.read_text()):
        name, version, _ = url.rsplit("-", 2)
        files = fetch(f"https://api.anaconda.org/package/conda-forge/{name}")["files"]
        license = next(
            f["attrs"].get("license")
            for f in files
            if f["basename"].endswith(f"/{url}.conda")
        )
        link = f"https://anaconda.org/conda-forge/{name}"
        entries.append((name, version, license or "See the project page", link))
    return entries


def main():
    # JupyterLab lists only what the application section does not already list.
    runtime = set(pinned(LOCKS["runtime"]))
    text, count = [HEADER], 0
    for key, title in SECTIONS:
        if key == "conda":
            entries = conda_entries()
        else:
            entries = [
                (n, v, pypi_license(n, v), f"https://pypi.org/project/{n}/{v}/")
                for n, v in pinned(LOCKS[key])
                if key != "studio" or (n, v) not in runtime
            ]
        count += len(entries)
        text.append(f"\n{title}\n")
        text += [f"{n} {v}\n  {lic}  {link}\n" for n, v, lic, link in sorted(entries)]
    (PACKAGE / "THIRD-PARTY-LICENSES").write_text("".join(text))
    print(f"THIRD-PARTY-LICENSES: {count} entries")


if __name__ == "__main__":
    main()
