"""Release gate for CloudFormation templates: Checkov, suppressions and account IDs.

Usage: python scan_template.py [TEMPLATE ...]   (default: infra/idp-agents-base.yaml)

Install the pinned scanner in its own virtual environment and put it on PATH, or set
CHECKOV to its path: python -m venv checkov-venv && checkov-venv/bin/pip install
checkov==3.4.14

The gate fails when:
- Checkov reports a failed check.
- A Checkov skip is stale, that is the check passes for that resource without the skip.
- A skip names a check that must be fixed, never suppressed (NEVER_SKIP).
- A literal 12-digit account ID appears outside the Mappings section.
"""

import json
import os
import re
import subprocess  # nosec B404 - runs the pinned Checkov binary with fixed arguments.
import sys
import tempfile
from pathlib import Path

import yaml

DEV = Path(__file__).resolve().parent.parent
CHECKOV_VERSION = "3.4.14"
# Secrets in user data or function environments are fixed in the template, not skipped.
NEVER_SKIP = {"CKV_AWS_45", "CKV_AWS_46"}
NEVER_SKIP_PREFIXES = ("CKV_SECRET_",)
ACCOUNT_ID = re.compile(r"(?<![0-9A-Za-z])[0-9]{12}(?![0-9A-Za-z])")


class _Loader(yaml.SafeLoader):
    """SafeLoader that drops CloudFormation tags such as !Sub and !Ref."""


_Loader.add_multi_constructor("!", lambda loader, suffix, node: None)


def skips(text: str) -> set[tuple[str, str]]:
    """The (resource, check) pairs suppressed in resource Metadata."""
    loader = _Loader(text)  # A SafeLoader subclass, so no Python objects are built.
    try:
        template = loader.get_single_data()
    finally:
        loader.dispose()
    resources = template["Resources"]
    return {
        (name, entry["id"])
        for name, resource in resources.items()
        for entry in ((resource.get("Metadata") or {}).get("checkov") or {}).get(
            "skip", []
        )
    }


def strip_skips(text: str) -> str:
    """Remove every `checkov:` Metadata block, keeping the rest of the template."""
    lines, out, depth = text.split("\n"), [], None
    for line in lines:
        indent = len(line) - len(line.lstrip())
        if depth is not None and (not line.strip() or indent > depth):
            continue
        depth = indent if line.strip() == "checkov:" else None
        if depth is None:
            out.append(line)
    stripped = "\n".join(out)
    if skips(stripped):
        raise ValueError("Checkov skips remain after stripping")
    return stripped


def account_ids_outside_mappings(text: str) -> list[str]:
    """Lines outside the Mappings section that carry a literal account ID."""
    found, section = [], None
    for number, line in enumerate(text.split("\n"), 1):
        if re.match(r"^[A-Za-z]\w*:", line):
            section = line.split(":")[0]
        if section != "Mappings" and ACCOUNT_ID.search(line):
            found.append(f"line {number}: {line.strip()[:120]}")
    return found


def forbidden_skips(pairs: set[tuple[str, str]]) -> list[str]:
    return sorted(
        f"{resource} {check}"
        for resource, check in pairs
        if check in NEVER_SKIP or check.startswith(NEVER_SKIP_PREFIXES)
    )


def checkov(path: Path) -> dict:
    """Run the pinned Checkov offline and return its CloudFormation results."""
    binary = os.environ.get("CHECKOV", "checkov")
    version = subprocess.run(  # nosec B603 - fixed arguments, no shell.
        [binary, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if version != CHECKOV_VERSION:
        raise SystemExit(f"Checkov {CHECKOV_VERSION} is required, found {version}")
    run = subprocess.run(  # nosec B603 - fixed arguments, no shell.
        [binary, "-f", str(path), "--framework", "cloudformation", "-o", "json"]
        + ["--skip-download", "--compact"],
        capture_output=True,
        text=True,
    )
    if run.returncode not in (0, 1):
        raise SystemExit(f"Checkov failed on {path.name}: {run.stderr[-500:]}")
    return json.loads(run.stdout)["results"]


def failed(results: dict) -> set[tuple[str, str]]:
    return {
        (check["resource"].split(".", 1)[1], check["check_id"])
        for check in results["failed_checks"]
    }


def scan(path: Path) -> list[str]:
    """All gate problems of one template, empty when it passes."""
    text = path.read_text()
    problems = [f"{r} {c}: Checkov failed" for r, c in sorted(failed(checkov(path)))]
    pairs = skips(text)
    problems += [
        f"{skip}: must be fixed, not skipped" for skip in forbidden_skips(pairs)
    ]
    with tempfile.TemporaryDirectory() as directory:
        bare = Path(directory) / path.name
        bare.write_text(strip_skips(text))
        needed = failed(checkov(bare))
    problems += [f"{r} {c}: stale skip" for r, c in sorted(pairs - needed)]
    problems += [f"account ID {line}" for line in account_ids_outside_mappings(text)]
    return problems


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv] or [DEV / "infra/idp-agents-base.yaml"]
    status = 0
    for path in paths:
        problems = scan(path)
        print(f"{path.name}: {'PASS' if not problems else 'FAIL'}")
        for problem in problems:
            print(f"  {problem}")
        status |= bool(problems)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
