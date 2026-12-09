"""The trace exporter signs OTLP uploads for the xray service and counts the results."""

from types import SimpleNamespace

import boto3
import pytest
import requests
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult

from idp_agents import tracing


def test_uploads_are_signed_for_xray_in_the_session_region():
    session = boto3.Session(
        aws_access_key_id="AKIDEXAMPLE",
        aws_secret_access_key="example-secret",
        region_name="us-west-2",
    )
    url = "https://xray.us-west-2.amazonaws.com/v1/traces"
    request = requests.Request(
        "POST", url, data=b"spans", headers={"Content-Type": "application/x-protobuf"}
    ).prepare()
    signed = tracing._SigV4(session, "us-west-2")(request)
    assert "/us-west-2/xray/aws4_request" in signed.headers["Authorization"]
    assert signed.body == b"spans"


def test_exporter_counts_and_trace_id_is_w3c_hex(monkeypatch):
    exporter = tracing._CountingExporter(endpoint="https://example.invalid/v1/traces")
    results = iter([SpanExportResult.SUCCESS, SpanExportResult.FAILURE])
    monkeypatch.setattr(
        tracing.OTLPSpanExporter, "export", lambda self, spans: next(results)
    )
    exporter.export([1, 2])
    exporter.export([3])
    assert (exporter.exported, exporter.failed) == (2, 1)
    with TracerProvider().get_tracer("test").start_as_current_span("run") as span:
        trace_id = tracing.trace_id_of(span)
    assert len(trace_id) == 32 and int(trace_id, 16) == span.get_span_context().trace_id


class FakeProvider:
    def __init__(self, flushed):
        self.flushed, self.timeouts = flushed, []

    def force_flush(self, timeout_millis):
        self.timeouts.append(timeout_millis)
        return self.flushed


def test_flush_fails_while_spans_are_still_waiting_to_export():
    exporter = tracing._CountingExporter(endpoint="https://example.invalid/v1/traces")
    traces = tracing.CloudWatchTraces("e", "s", FakeProvider(True), exporter)
    assert traces.flush() == {"exported": 0, "failed": 0}
    traces.provider = FakeProvider(False)
    with pytest.raises(RuntimeError, match="still waiting"):
        traces.flush()


def test_the_exporter_ignores_proxy_settings_from_the_environment(monkeypatch):
    import strands.telemetry

    provider = TracerProvider()
    monkeypatch.setattr(
        strands.telemetry,
        "StrandsTelemetry",
        lambda: SimpleNamespace(tracer_provider=provider),
    )
    monkeypatch.setattr(tracing, "_ACTIVE", None)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "test")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    sessions, original = [], requests.Session
    monkeypatch.setattr(
        tracing.requests, "Session", lambda: sessions.append(original()) or sessions[-1]
    )
    traces = tracing.enable_cloudwatch_traces("test")
    assert traces.endpoint == "https://xray.us-west-2.amazonaws.com/v1/traces"
    assert len(sessions) == 1 and sessions[0].trust_env is False
    provider.shutdown()
