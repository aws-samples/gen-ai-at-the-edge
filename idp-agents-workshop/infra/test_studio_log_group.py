"""Unit tests for the StudioLogGroup custom resource, loaded from idp-agents-base.yaml."""

import re
import textwrap
import types
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).with_name("idp-agents-base.yaml")
STACK = "arn:aws:cloudformation:us-west-2:111122223333:stack/idp-agents/abc"


def function_source(name="StudioLogGroupFunction"):
    text = TEMPLATE.read_text()
    start = re.search(rf"^  {name}:\n", text, re.M).end()
    body = text[start:]
    body = body[
        : re.search(r"^  \S", body, re.M).start()
    ]  # the next resource or its comment
    code = body.split("        ZipFile: |\n", 1)[1]
    return textwrap.dedent(code).rstrip() + "\n"


module = types.ModuleType("studio_log_group")
exec(
    compile(function_source(), "studio_log_group", "exec"), module.__dict__
)  # nosec B102


class AlreadyExists(Exception):
    pass


class FakeLogs:
    def __init__(self, groups=None, tags=None, fail_retention=False):
        self.groups = dict(groups or {})
        self.tags = tags or {}
        self.fail_retention = fail_retention
        self.exceptions = types.SimpleNamespace(
            ResourceAlreadyExistsException=AlreadyExists
        )
        self.calls = []

    def describe_log_groups(self, logGroupNamePrefix):
        names = [n for n in self.groups if n.startswith(logGroupNamePrefix)]
        return {"logGroups": [{"logGroupName": n} for n in names]}

    def create_log_group(self, logGroupName, tags):
        self.calls.append("create")
        if logGroupName in self.groups:
            raise AlreadyExists()
        self.groups[logGroupName] = None
        self.tags = dict(tags)

    def put_retention_policy(self, logGroupName, retentionInDays):
        self.calls.append("retention")
        if self.fail_retention:
            raise RuntimeError("throttled")
        self.groups[logGroupName] = retentionInDays

    def list_tags_for_resource(self, resourceArn):
        assert (
            resourceArn
            == "arn:aws:logs:us-west-2:111122223333:log-group:/aws/sagemaker/studio"
        )
        return {"tags": self.tags}

    def delete_log_group(self, logGroupName):
        self.calls.append("delete")
        del self.groups[logGroupName]


def event(kind, physical=None):
    result = {"RequestType": kind, "StackId": STACK}
    if physical:
        result["PhysicalResourceId"] = physical
    return result


def test_creates_and_later_deletes_when_absent():
    logs = FakeLogs()
    physical = module.apply(event("Create"), logs)
    assert physical == "created:" + STACK
    assert logs.groups == {"/aws/sagemaker/studio": 14}
    assert logs.tags["workshop"] == "idp-agents-workshop"
    assert module.apply(event("Delete", physical), logs) == physical
    assert logs.groups == {}


def test_existing_group_is_never_changed():
    logs = FakeLogs({"/aws/sagemaker/studio": 30}, {"owner": "someone"})
    physical = module.apply(event("Create"), logs)
    assert physical == "existing" and logs.calls == []
    module.apply(event("Delete", physical), logs)
    assert logs.groups == {"/aws/sagemaker/studio": 30} and logs.calls == []


def test_similar_prefix_is_not_an_existing_group():
    logs = FakeLogs({"/aws/sagemaker/studio-other": 7})
    assert module.apply(event("Create"), logs).startswith("created:")


def test_delete_requires_this_stack_tag():
    logs = FakeLogs({"/aws/sagemaker/studio": 14}, {"WorkshopStackId": "another stack"})
    module.apply(event("Delete", "created:" + STACK), logs)
    assert "/aws/sagemaker/studio" in logs.groups


def test_failed_retention_removes_the_new_group():
    logs = FakeLogs(fail_retention=True)
    with pytest.raises(RuntimeError):
        module.apply(event("Create"), logs)
    assert logs.groups == {}


def test_update_keeps_ownership():
    assert module.apply(event("Update", "existing"), FakeLogs()) == "existing"
