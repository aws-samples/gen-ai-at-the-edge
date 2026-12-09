"""The template release gate: suppressions, stale skips and account IDs.

The static checks run on every suite. The Checkov run needs the pinned scanner on PATH
or in CHECKOV and is skipped otherwise. The release step runs release/scan_template.py.
"""

import importlib.util
import os
import shutil
import subprocess  # nosec B404 - asks Checkov for its version.

import pytest

from workshop import DEV

spec = importlib.util.spec_from_file_location(
    "scan_template", DEV / "release/scan_template.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

BASE = DEV / "infra/idp-agents-base.yaml"
SAMPLE = """\
Mappings:
  Images:
    us-west-2: {Account: '123456789012'}
Resources:
  Instance:
    Type: AWS::EC2::Instance
    Metadata:
      checkov:
        skip:
          - id: CKV_AWS_46
            comment: >-
              A reason over
              two lines.
      AWS::CloudFormation::Init:
        config: {}
    Properties:
      ImageId: !Sub 'arn:aws:ec2:us-west-2:210987654321:image/x'
"""


def test_skips_are_read_and_stripped_without_touching_the_rest():
    assert gate.skips(SAMPLE) == {("Instance", "CKV_AWS_46")}
    stripped = gate.strip_skips(SAMPLE)
    assert gate.skips(stripped) == set()
    assert "AWS::CloudFormation::Init" in stripped and "ImageId" in stripped
    assert SAMPLE.count("\n") - stripped.count("\n") == 6


def test_secret_checks_can_never_be_skipped():
    pairs = {("A", "CKV_AWS_46"), ("B", "CKV_SECRET_6"), ("C", "CKV_AWS_18")}
    assert gate.forbidden_skips(pairs) == ["A CKV_AWS_46", "B CKV_SECRET_6"]


def test_account_ids_are_allowed_only_in_mappings():
    found = gate.account_ids_outside_mappings(SAMPLE)
    assert len(found) == 1 and "210987654321" in found[0]
    assert not gate.account_ids_outside_mappings(
        "Resources:\n  X: {Hash: a1234567890123b}"
    )


def test_the_base_template_has_no_forbidden_skip_or_literal_account_id():
    text = BASE.read_text()
    assert gate.forbidden_skips(gate.skips(text)) == []
    assert gate.account_ids_outside_mappings(text) == []


def test_the_pinned_checkov_passes_the_base_template(monkeypatch):
    binary = os.environ.get("CHECKOV") or shutil.which("checkov")
    version = (
        binary
        and subprocess.run(  # nosec B603 - fixed arguments, no shell.
            [binary, "--version"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    if version != gate.CHECKOV_VERSION:
        pytest.skip(f"Set CHECKOV to Checkov {gate.CHECKOV_VERSION}, found {version}")
    monkeypatch.setenv("CHECKOV", binary)
    assert gate.scan(BASE) == []
