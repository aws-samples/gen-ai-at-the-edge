"""The Lab 3 latency measurement, its Run Command path and its CloudWatch data.

These tests use a fake guard. They check the measurement code, not live latency.
"""

import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
import yaml

from app import idp_publish as publisher
from idp_agents import latency
from workshop import DEV

GUARD = "http://10.0.128.10:8080/v1"
TARGET = {
    "region": "us-west-2",
    "account": "123456789012",
    "stack_id": "arn:aws:cloudformation:us-west-2:123456789012:stack/workshop/abc",
    "bucket": "workshop-artifacts",
    "instance_id": "i-0123456789abcdef0",
    "document": "workshop-publish",
    "latency_document": "workshop-latency",
    "domain": "example.cloudfront.net",
    "requirements_sha256": "a" * 64,
}


class Connection:
    base_url = GUARD
    model_id = "Qwen/Qwen3.5-9B"

    def read_token(self):
        return "test-token"


def stream(request):
    """A guard that streams three content chunks and the usage."""
    assert request.url == GUARD + "/chat/completions"
    assert request.headers["authorization"] == "Bearer test-token"
    assert json.loads(request.content) == latency.request_body(Connection.model_id)
    chunks = [{"choices": [{"delta": {"role": "assistant"}}]}]
    chunks += [{"choices": [{"delta": {"content": word}}]} for word in ("a", "b", "c")]
    chunks += [{"choices": [], "usage": {"completion_tokens": 3}}]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body)


def fake_measure(monkeypatch, handler, source="LocalZone", requests=3):
    calls = []

    def counted(request):
        calls.append(request)
        return handler(request)

    transport = httpx.MockTransport(counted)
    monkeypatch.setattr(
        latency.httpx, "Client", partial(httpx.Client, transport=transport)
    )
    return latency.measure(source, requests, Connection()), calls


def test_the_request_passes_the_guard_limits():
    pytest.importorskip("fastapi")
    path = DEV / "infra/gpu/inference_guard.py"
    spec = importlib.util.spec_from_file_location("guard_for_latency", path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    body = latency.request_body(guard.MODEL)
    guard.validate_body(body)  # Raises HTTPException for a rejected request.
    assert body["stream"] is True and body["max_tokens"] == latency.MAX_TOKENS


def test_measure_discards_the_warm_up_and_times_every_sample(monkeypatch):
    result, calls = fake_measure(monkeypatch, stream)
    assert len(calls) == 4  # one warm-up and three timed requests
    assert result["source"] == "LocalZone" and len(result["samples"]) == 3
    for sample in result["samples"]:
        assert 0 < sample["ttft_ms"] <= sample["ttlt_ms"]
        assert sample["completion_tokens"] == 3
    assert latency.check_result(result, "LocalZone", 3) is result


def test_a_stream_without_tokens_fails(monkeypatch):
    def empty(request):
        return httpx.Response(200, text="data: [DONE]\n\n")

    with pytest.raises(ValueError, match="no tokens"):
        fake_measure(monkeypatch, empty)


def test_a_stream_over_the_size_or_time_limit_fails(monkeypatch):
    def endless(request):
        return httpx.Response(200, content=b"data: {}\n" * 30_000)

    with pytest.raises(ValueError, match="sample limits"):
        fake_measure(monkeypatch, endless)
    monkeypatch.setattr(latency, "SAMPLE_SECONDS", 0.0)
    with pytest.raises(ValueError, match="sample limits"):
        fake_measure(monkeypatch, stream)


def test_measure_bounds_the_source_and_the_request_count():
    with pytest.raises(ValueError, match="source"):
        latency.measure("Elsewhere", 3, Connection())
    for count in (0, 21, True, "5"):
        with pytest.raises(ValueError, match="between 1 and 20"):
            latency.measure("LocalZone", count, Connection())


def sample(ttft, ttlt, tokens=64):
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ttft_ms": ttft,
        "ttlt_ms": ttlt,
        "completion_tokens": tokens,
    }


def result(source, samples):
    return {
        "source": source,
        "model_id": "Qwen/Qwen3.5-9B",
        "max_tokens": latency.MAX_TOKENS,
        "samples": samples,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"source": "ParentRegion"},
        {"max_tokens": 128},
        {"samples": [sample(10.0, 20.0)] * 2},
        {"samples": [sample(30.0, 20.0)]},
        {"samples": [sample(10.0, 20.0, tokens=0)]},
        {"samples": [{**sample(10.0, 20.0), "timestamp": "2020-01-01T00:00:00+00:00"}]},
        {"samples": [{**sample(10.0, 20.0), "ttft_ms": "10"}]},
        {"samples": ["not a sample"]},
        {"samples": [{**sample(10.0, 20.0), "timestamp": "yesterday"}]},
        {"samples": [{**sample(10.0, 20.0), "timestamp": None}]},
    ],
)
def test_check_result_rejects_mismatched_or_invalid_samples(change):
    with pytest.raises(ValueError, match="measurement"):
        latency.check_result(
            {**result("LocalZone", [sample(10.0, 20.0)]), **change}, "LocalZone", 1
        )


@pytest.mark.parametrize("value", [None, [], "LocalZone"])
def test_check_result_rejects_a_result_that_is_not_an_object(value):
    with pytest.raises(ValueError, match="does not match"):
        latency.check_result(value, "LocalZone", 1)


def test_summary_and_metric_data_keep_the_sources_apart():
    zone = result("LocalZone", [sample(float(t), float(t) + 900) for t in range(1, 11)])
    region = result("ParentRegion", [sample(30.0, 950.0)])
    summary = latency.summary(zone)
    assert (summary["ttft_ms_p50"], summary["ttft_ms_p90"]) == (5.0, 9.0)
    assert summary["completion_tokens"] == [64]
    data = latency.metric_data([zone, region])
    assert len(data) == 22
    assert {d["MetricName"] for d in data} == {"TimeToFirstToken", "TimeToLastToken"}
    assert {d["Dimensions"][0]["Value"] for d in data} == {"LocalZone", "ParentRegion"}
    assert all(d["Unit"] == "Milliseconds" and d["Timestamp"].tzinfo for d in data)
    html = latency.latency_report([region, zone]).data
    assert "First token p50 (ms)" in html and "LocalZone" in html


class FakeSsm:
    def __init__(self, outcomes):
        self.outcomes, self.sent = list(outcomes), []

    def send_command(self, **kwargs):
        self.sent.append(kwargs)
        return {"Command": {"CommandId": "c" * 36}}

    def get_command_invocation(self, **kwargs):
        return self.outcomes.pop(0)

    def close(self):
        pass


def run_command(monkeypatch, outcomes, requests=1):
    ssm = FakeSsm(outcomes)
    session = SimpleNamespace(client=lambda name, config: ssm)
    monkeypatch.setattr(publisher, "_session", lambda: session)
    monkeypatch.setattr(publisher.time, "sleep", lambda seconds: None)
    return publisher.measure_local_zone_latency(TARGET, requests), ssm


def test_run_command_returns_the_validated_local_zone_measurement(monkeypatch):
    measured = result("LocalZone", [sample(10.0, 20.0)])
    outcomes = [
        {"Status": "InProgress"},
        {"Status": "Success", "StandardOutputContent": json.dumps(measured) + "\n"},
    ]
    received, ssm = run_command(monkeypatch, outcomes)
    assert (
        received["command_id"] == "c" * 36
        and received["samples"] == measured["samples"]
    )
    assert ssm.sent == [
        {
            "InstanceIds": [TARGET["instance_id"]],
            "DocumentName": "workshop-latency",
            "Parameters": {"Requests": ["1"]},
            "TimeoutSeconds": 60,
        }
    ]


def test_run_command_reports_a_failed_or_invalid_measurement(monkeypatch):
    failed = {
        "Status": "Failed",
        "StandardErrorContent": "Publish the Lab 2 release first.",
    }
    with pytest.raises(RuntimeError, match="Failed: Publish the Lab 2 release first"):
        run_command(monkeypatch, [failed])
    wrong = result("ParentRegion", [sample(10.0, 20.0)])
    success = {"Status": "Success", "StandardOutputContent": json.dumps(wrong)}
    with pytest.raises(ValueError, match="LocalZone measurement"):
        run_command(monkeypatch, [success])
    with pytest.raises(ValueError, match="between 1 and 20"):
        run_command(monkeypatch, [], requests=50)


def test_the_cli_runs_the_measurement_only_with_a_count(monkeypatch, capsys):
    from app import cli

    measured = []
    monkeypatch.setattr(
        latency, "measure", lambda source, n: measured.append((source, n)) or {"n": n}
    )
    monkeypatch.setattr(sys, "argv", ["cli", "latency", "7"])
    cli.main()
    assert measured == [("LocalZone", 7)] and json.loads(capsys.readouterr().out) == {
        "n": 7
    }
    for count in ("-1", "\u0663", "7 "):  # The Arabic-Indic digit three is not ASCII.
        monkeypatch.setattr(sys, "argv", ["cli", "latency", count])
        with pytest.raises(SystemExit):
            cli.main()
    assert measured == [("LocalZone", 7)]


def test_the_template_bounds_the_document_and_the_metric_namespace():
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
    # Loader subclasses SafeLoader and only drops CloudFormation tags.
    loader = Loader((DEV / "infra/idp-agents-base.yaml").read_text())
    try:
        template = loader.get_single_data()
    finally:
        loader.dispose()
    resources = template["Resources"]
    document = resources["ParticipantLatencyDocument"]["Properties"]["Content"]
    pattern = document["parameters"]["Requests"]["allowedPattern"]
    assert [n for n in range(0, 30) if re.fullmatch(pattern, str(n))] == list(
        range(1, 21)
    )
    script = "\n".join(document["mainSteps"][0]["inputs"]["runCommand"])
    assert "--property=User=idp-app" in script and '"$SSM_Requests"' in script
    statements = resources["ParticipantPublishPolicy"]["Properties"]["PolicyDocument"][
        "Statement"
    ]
    metrics = next(s for s in statements if s.get("Sid") == "PublishLatencyMetrics")
    assert metrics["Action"] == "cloudwatch:PutMetricData"
    assert metrics["Condition"] == {
        "StringEquals": {"cloudwatch:namespace": latency.NAMESPACE}
    }
    assert "ParticipantLatencyDocument" in template["Outputs"]
