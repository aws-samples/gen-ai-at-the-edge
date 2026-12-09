"""Build the hashed dependency locks and embed them into the base template.

Usage:
  python build_locks.py compile   Resolve both locks with uv and rebuild the wheel mirror list.
  python build_locks.py embed     Write the locks, the mirror list and their hashes into the
                                  template, and copy both locks into the participant package.
  python build_locks.py check     Exit 1 when the template, its pinned hashes or the package
                                  copies differ.

The application instance installs runtime.lock offline from the wheels in
runtime-artifacts.txt. JupyterLab installs studio.lock from PyPI.
"""

import hashlib
import json
import os
import re

# subprocess runs only the uv resolver with fixed arguments.
import subprocess  # nosec B404
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent.parent / "package"
TEMPLATE = HERE.parent / "idp-agents-base.yaml"
RUNTIME, STUDIO, ARTIFACTS = (
    HERE / n for n in ("runtime.lock", "studio.lock", "runtime-artifacts.txt")
)
# The participant package carries byte-identical copies: releases must match the stack.
COPIES = {
    PACKAGE / "localzone/requirements.lock": RUNTIME,
    PACKAGE / "support/studio-requirements.lock": STUDIO,
}
# Packages uploaded after this date are not considered, so compile is repeatable.
EXCLUDE_NEWER = "2026-12-07T00:00:00Z"
UV_ARGS = [
    "--generate-hashes",
    "--python-version=3.12",
    "--python-platform=x86_64-manylinux_2_28",
    f"--exclude-newer={EXCLUDE_NEWER}",
    "--no-header",
    "--quiet",
]
# RuntimeRevision is the SHA-256 of these embedded files joined by NUL, in this order.
REVISION_FILES = (
    "bootstrap.sh",
    "publish.py",
    "requirements.lock",
    "runtime-artifacts.txt",
)
FILE_HEADER = "            /usr/local/lib/idp/{}:\n              content: |"
PYPI_HOST = "https://files.pythonhosted.org/"
# Amazon Linux 2023 has glibc 2.34.
GLIBC = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}


def block(text, header, indent):
    """Return the start, the end and the de-indented content of a literal block."""
    start = text.index(header + "\n") + len(header) + 1
    lines = text[start:].split("\n")
    end = 0
    while end < len(lines) and (
        not lines[end].strip() or lines[end].startswith(" " * indent)
    ):
        end += 1
    while end and not lines[end - 1].strip():
        end -= 1
    body = "".join(line[indent:] + "\n" for line in lines[:end])
    return start, start + len("\n".join(lines[:end])), body


def replace(text, header, indent, content):
    start, end, _ = block(text, header, indent)
    body = "\n".join(
        " " * indent + line if line else "" for line in content.split("\n")[:-1]
    )
    return text[:start] + body + text[end:]


def wheel_rank(filename):
    """Rank a wheel for CPython 3.12 on manylinux x86_64, lower is better, None if unusable."""
    python, abi, platform = filename[:-4].split("-")[-3:]
    pythons = python.split(".")
    if (
        abi == "none"
        and platform == "any"
        and any(p.startswith("py3") for p in pythons)
    ):
        return 3
    usable = False
    for tag in platform.split("."):
        name = tag.removesuffix("_x86_64")
        if name == tag or not name.startswith("manylinux"):
            continue
        glibc = GLIBC.get(name) or tuple(int(v) for v in name.split("_")[1:3])
        usable = usable or glibc <= (2, 34)
    if not usable:
        return None
    if "cp312" in pythons and abi == "cp312":
        return 1
    if abi == "abi3" and any(
        re.fullmatch(r"cp3(\d+)", p) and int(p[3:]) <= 12 for p in pythons
    ):
        return 2
    if abi == "none" and any(p.startswith("py3") for p in pythons):
        return 2
    return None


def pinned(lock_text):
    """Return (name, version, hashes) for each requirement of a hashed lock."""
    entries = []
    for chunk in re.split(r"\n(?=\S)", lock_text):
        match = re.match(r"([A-Za-z0-9._-]+)==(\S+)", chunk)
        if match:
            entries.append(
                (*match.groups(), set(re.findall(r"sha256:([a-f0-9]{64})", chunk)))
            )
    return entries


def wheel_entries(lock_text):
    lines = []
    for name, version, hashes in pinned(lock_text):
        url = f"https://pypi.org/pypi/{name}/{version}/json"
        # B310: the scheme and host are fixed to https://pypi.org.
        with urllib.request.urlopen(url, timeout=30) as response:  # nosec B310
            files = json.load(response)["urls"]
        wheels = [
            (wheel_rank(f["filename"]), f["filename"], f)
            for f in files
            if f["packagetype"] == "bdist_wheel" and f["digests"]["sha256"] in hashes
        ]
        wheels = sorted(w for w in wheels if w[0] is not None)
        if not wheels:
            raise SystemExit(
                f"No wheel for CPython 3.12 manylinux x86_64: {name}=={version}"
            )
        chosen = wheels[0][2]
        if not chosen["url"].startswith(PYPI_HOST):
            raise SystemExit(f"Unexpected wheel host: {chosen['url']}")
        lines.append(f"{chosen['digests']['sha256']}  {chosen['url']}")
    return lines


def compile_locks():
    uv = ["uv", "pip", "compile", "pyproject.toml", *UV_ARGS]
    studio = ["--extra", "studio", "-c", os.path.relpath(RUNTIME, PACKAGE)]
    for extra, output in (([], RUNTIME), (studio, STUDIO)):
        command = [*uv, *extra, "-o", str(output)]
        subprocess.run(command, cwd=PACKAGE, check=True)  # nosec B603
    # Keep the micromamba and conda OCR artifacts, rebuild the wheel entries.
    _, _, current = block(TEMPLATE.read_text(), "      Artifacts: |", 8)
    kept = [line for line in current.splitlines() if PYPI_HOST not in line]
    ARTIFACTS.write_text("\n".join(kept + wheel_entries(RUNTIME.read_text())) + "\n")


def embedded(text):
    """Return the template with the files of this folder embedded and their hashes updated."""
    runtime, studio, artifacts = (p.read_text() for p in (RUNTIME, STUDIO, ARTIFACTS))
    sources = {"requirements.lock": runtime, "runtime-artifacts.txt": artifacts}
    for name, content in sources.items():
        text = replace(text, FILE_HEADER.format(name), 16, content)
    text = replace(text, "      Artifacts: |", 8, artifacts)
    text = replace(text, "      WorkshopRequirementsLock: |", 8, studio)
    files = [block(text, FILE_HEADER.format(n), 16)[2].encode() for n in REVISION_FILES]
    digests = {
        "RuntimeRevision": hashlib.sha256(b"\0".join(files)).hexdigest(),
        "RuntimeRequirementsSha256": hashlib.sha256(runtime.encode()).hexdigest(),
        "StudioRequirementsSha256": hashlib.sha256(studio.encode()).hexdigest(),
    }
    for name, value in digests.items():
        pattern = rf"(\n  {name}:\n    Type: String\n    Default: )[a-f0-9]{{64}}"
        text, count = re.subn(pattern, rf"\g<1>{value}", text)
        if count != 1:
            raise SystemExit(f"{name} default not found exactly once")
    # The JupyterLab loader runs the archive installer only with this pinned hash.
    installer = block(text, "      WorkshopInstallerScript: |", 8)[2].encode()
    text, count = re.subn(
        r"(WORKSHOP_INSTALLER_SHA256=)[a-f0-9]{64}",
        rf"\g<1>{hashlib.sha256(installer).hexdigest()}",
        text,
    )
    if count != 1:
        raise SystemExit("WORKSHOP_INSTALLER_SHA256 not found exactly once")
    return text


def main(command):
    if command == "compile":
        compile_locks()
    elif command == "embed":
        TEMPLATE.write_text(embedded(TEMPLATE.read_text()))
        for copy, source in COPIES.items():
            copy.write_bytes(source.read_bytes())
    elif command == "check":
        stale = [c.name for c, s in COPIES.items() if c.read_bytes() != s.read_bytes()]
        if embedded(TEMPLATE.read_text()) != TEMPLATE.read_text() or stale:
            raise SystemExit(
                "The template or package locks differ. Run: build_locks.py embed"
            )
    else:
        raise SystemExit(__doc__)
    print(command, "done")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
