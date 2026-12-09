"""Send Strands agent spans to the CloudWatch OTLP traces endpoint, signed with SigV4.

CloudWatch Transaction Search stores the spans in the aws/spans log group. The space's
execution role signs each upload, and the endpoint authorizes it as xray:PutTraceSegments.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import boto3
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult


class _SigV4(requests.auth.AuthBase):
    """Sign each OTLP request for the xray service with the current role credentials."""

    def __init__(self, session: boto3.Session, region: str):
        self.session, self.region = session, region

    def __call__(self, request):
        signed = AWSRequest(
            method=request.method,
            url=request.url,
            data=request.body,
            headers={"Content-Type": request.headers["Content-Type"]},
        )
        credentials = self.session.get_credentials().get_frozen_credentials()
        SigV4Auth(credentials, "xray", self.region).add_auth(signed)
        request.headers.update(dict(signed.headers))
        return request


class _CountingExporter(OTLPSpanExporter):
    """Count exported and failed spans so the notebook can confirm the upload."""

    exported = 0
    failed = 0

    def export(self, spans):
        result = super().export(spans)
        if result is SpanExportResult.SUCCESS:
            self.exported += len(spans)
        else:
            self.failed += len(spans)
        return result


@dataclass
class CloudWatchTraces:
    endpoint: str
    service_name: str
    provider: object
    exporter: _CountingExporter

    def flush(self) -> dict:
        """Export buffered spans now and report the totals."""
        if not self.provider.force_flush(timeout_millis=60_000):
            raise RuntimeError(
                "Spans are still waiting to export. Run this step again."
            )
        return {"exported": self.exporter.exported, "failed": self.exporter.failed}


_ACTIVE: CloudWatchTraces | None = None


def enable_cloudwatch_traces(service_name: str) -> CloudWatchTraces:
    """Register the exporter once per kernel; later Strands agents emit spans to it."""
    global _ACTIVE
    if _ACTIVE is not None:
        return _ACTIVE
    session = boto3.Session()
    if not session.region_name:
        raise RuntimeError("Set the AWS Region before enabling traces")
    os.environ.setdefault("OTEL_SERVICE_NAME", service_name)
    from strands.telemetry import StrandsTelemetry

    endpoint = f"https://xray.{session.region_name}.amazonaws.com/v1/traces"
    http = requests.Session()
    http.trust_env = False  # No proxy or CA bundle from the environment.
    http.auth = _SigV4(session, session.region_name)
    exporter = _CountingExporter(endpoint=endpoint, session=http, timeout=30)
    provider = StrandsTelemetry().tracer_provider
    provider.add_span_processor(BatchSpanProcessor(exporter))
    _ACTIVE = CloudWatchTraces(
        endpoint, os.environ["OTEL_SERVICE_NAME"], provider, exporter
    )
    return _ACTIVE


def trace_id_of(span) -> str:
    """Return the W3C trace ID that the CloudWatch Traces page accepts."""
    return format(span.get_span_context().trace_id, "032x")
