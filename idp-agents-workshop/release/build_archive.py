"""Build the participant archive that the stack installs into JupyterLab.

Usage: python build_archive.py OUTPUT.tar.gz
Writes package/SHA256SUMS and a reproducible archive, then installs the archive with the
installer embedded in the base template. Prints the SHA-256 for WorkshopContentSha256.
"""

import gzip
import hashlib
import importlib.util
import io
import sys
import tarfile
import tempfile
from pathlib import Path

DEV = Path(__file__).resolve().parent.parent
PACKAGE = DEV / "package"
TOP = "idp-agents-workshop"
sys.path.insert(0, str(DEV / "infra/locks"))
from build_locks import TEMPLATE, block  # noqa: E402

# Development files that stay out of the participant archive.
SKIPPED_DIRS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", "outputs"}
SKIPPED_NAMES = {".DS_Store", "SHA256SUMS"}


def members():
    files = []
    for path in sorted(PACKAGE.rglob("*")):
        relative = path.relative_to(PACKAGE)
        if (
            path.is_file()
            and not SKIPPED_DIRS & set(relative.parts)
            and path.name not in SKIPPED_NAMES
            and not path.name.startswith("test_")
            and path.suffix != ".pyc"
        ):
            if path.is_symlink():
                raise SystemExit(f"Symbolic links are not allowed: {relative}")
            files.append(relative.as_posix())
    return files


def build(output):
    files = members()
    sums = "".join(
        f"{hashlib.sha256((PACKAGE / f).read_bytes()).hexdigest()}  {f}\n"
        for f in files
    )
    (PACKAGE / "SHA256SUMS").write_text(sums)
    buffer = io.BytesIO()
    # Fixed timestamps, owners and modes make the archive bytes repeatable.
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as stream:
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name in [*files, "SHA256SUMS"]:
                content = (PACKAGE / name).read_bytes()
                info = tarfile.TarInfo(f"{TOP}/{name}")
                info.size, info.mode, info.mtime = len(content), 0o644, 0
                tar.addfile(info, io.BytesIO(content))
    Path(output).write_bytes(buffer.getvalue())
    return len(files) + 1


def installer():
    """Load the archive installer exactly as the template embeds it."""
    source = block(TEMPLATE.read_text(), "      WorkshopInstallerScript: |", 8)[2]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "workshop_installer.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("workshop_installer", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def main(output):
    count = build(output)
    digest = hashlib.sha256(Path(output).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as home:
        destination = Path(home) / TOP
        installer().install(Path(output), digest, destination)
        installed = sorted(
            p.relative_to(destination).as_posix()
            for p in destination.rglob("*")
            if p.is_file()
        )
    expected = sorted([*members(), "SHA256SUMS", ".workshop-content.sha256"])
    if installed != expected:
        raise SystemExit("The installed files differ from the package")
    size = Path(output).stat().st_size
    print(f"{output}: {count} files, {size} bytes, installer check passed")
    print(f"WorkshopContentSha256={digest}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].endswith(".tar.gz"):
        raise SystemExit(__doc__)
    main(sys.argv[1])
