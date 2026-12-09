"""Unit tests for the Preflight custom resource, loaded from idp-agents-base.yaml."""

import types

import pytest

from test_studio_log_group import function_source

module = types.ModuleType("preflight")
exec(
    compile(function_source("PreflightFunction"), "preflight", "exec"), module.__dict__
)  # nosec B102

PROPS = {
    "ZoneId": "usw2-lax1-az2",
    "GpuInstanceType": "g7e.4xlarge",
    "AppInstanceType": "t3.medium",
    "StudioInstanceType": "ml.t3.large",
    "StudioQuotaCode": "L-2733D4D5",
}
REGION = "us-west-2"


class NoSuchResource(Exception):
    pass


class FakeEc2:
    def __init__(self, opted_in=True, offered=("g7e.4xlarge", "t3.medium")):
        self.opted_in, self.offered = opted_in, set(offered)

    def describe_availability_zones(self, AllAvailabilityZones, Filters):
        assert Filters == [{"Name": "zone-id", "Values": ["usw2-lax1-az2"]}]
        status = "opted-in" if self.opted_in else "not-opted-in"
        zone = {"ZoneName": "us-west-2-lax-1b", "GroupName": "us-west-2-lax-1"}
        return {"AvailabilityZones": [dict(zone, OptInStatus=status)]}

    def describe_instance_type_offerings(self, LocationType, Filters):
        assert Filters[0] == {"Name": "location", "Values": ["us-west-2-lax-1b"]}
        itype = Filters[1]["Values"][0]
        return {"InstanceTypeOfferings": [{}] if itype in self.offered else []}

    def describe_instance_types(self, InstanceTypes):
        cpus = {"g7e.4xlarge": 16, "t3.medium": 2}[InstanceTypes[0]]
        return {"InstanceTypes": [{"VCpuInfo": {"DefaultVCpus": cpus}}]}


class FakeQuotas:
    DEFAULTS = {"L-DB2E81BA": 0, "L-1216C47A": 5, "L-2733D4D5": 6, "L-B683BCB0": 2}

    def __init__(self, **applied):
        self.applied = applied
        self.exceptions = types.SimpleNamespace(NoSuchResourceException=NoSuchResource)

    def get_service_quota(self, ServiceCode, QuotaCode):
        if QuotaCode not in self.applied:
            raise NoSuchResource()
        return {"Quota": {"Value": float(self.applied[QuotaCode])}}

    def get_aws_default_service_quota(self, ServiceCode, QuotaCode):
        return {"Quota": {"Value": float(self.DEFAULTS[QuotaCode])}}


class FakeSageMaker:
    def __init__(self, domains=0):
        self.pages = [{"Domains": [{}] * domains}]

    def get_paginator(self, name):
        assert name == "list_domains"
        return types.SimpleNamespace(paginate=lambda: self.pages)


def run(ec2=None, sq=None, sm=None):
    sq = sq or FakeQuotas(**{"L-DB2E81BA": 16})
    return module.findings(PROPS, REGION, ec2 or FakeEc2(), sq, sm or FakeSageMaker())


def test_ready_account_passes():
    assert run() == []


def test_zone_group_not_enabled():
    (message,) = run(ec2=FakeEc2(opted_in=False))
    assert message.startswith("Enable the zone group us-west-2-lax-1 ")
    assert message.endswith("(Getting started, Prepare the account).")


def test_gpu_not_offered():
    (message,) = run(ec2=FakeEc2(offered=("t3.medium",)))
    assert (
        message
        == "us-west-2-lax-1b does not offer g7e.4xlarge now. Create the stack later."
    )


def test_default_gpu_quota_is_reported():
    (message,) = run(sq=FakeQuotas())
    assert "at least 16 vCPUs for Running On-Demand G and VT instances" in message
    assert "The current quota is 0 " in message


def test_standard_quota_too_low():
    (message,) = run(sq=FakeQuotas(**{"L-DB2E81BA": 16, "L-1216C47A": 1}))
    assert "at least 2 vCPUs for Running On-Demand Standard" in message


def test_jupyterlab_quota_zero():
    (message,) = run(sq=FakeQuotas(**{"L-DB2E81BA": 16, "L-2733D4D5": 0}))
    assert "Studio JupyterLab Apps running on ml.t3.large instances" in message


def test_domain_quota_reached():
    (message,) = run(sm=FakeSageMaker(domains=2))
    assert message.startswith("The account has 2 SageMaker AI domains in us-west-2")


def test_findings_are_combined():
    found = run(ec2=FakeEc2(offered=()), sq=FakeQuotas(), sm=FakeSageMaker(domains=2))
    assert len(found) == 4  # two offerings, the GPU quota and the domains


def test_handler_reports_errors_and_deletes(monkeypatch):
    sent = []
    monkeypatch.setattr(
        module, "send", lambda event, status, reason: sent.append((status, reason))
    )
    monkeypatch.setattr(
        module.boto3, "client", lambda name: pytest.fail("no client on Delete")
    )
    event = {
        "RequestType": "Delete",
        "StackId": "arn:aws:cloudformation:us-west-2:1:stack/s/i",
    }
    module.handler(event, None)

    def denied(name):
        raise RuntimeError("blocked")

    monkeypatch.setattr(module.boto3, "client", denied)
    module.handler(dict(event, RequestType="Create", ResourceProperties=PROPS), None)
    assert sent[0][0] == "SUCCESS"
    assert sent[1][0] == "FAILED" and "(RuntimeError)" in sent[1][1]


def test_send_requires_https():
    with pytest.raises(ValueError):
        module.send(
            {
                "ResponseURL": "http://example.com",
                "StackId": "",
                "RequestId": "",
                "LogicalResourceId": "",
            },
            "SUCCESS",
            "",
        )
