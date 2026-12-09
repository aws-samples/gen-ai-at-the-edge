"""Measure time to first token and time to last token against the inference guard.

The same code runs in JupyterLab in the parent Region and, through Run Command, on the
application instance in the Local Zone. Both send identical bounded streaming requests
to the same guard, so the two results differ by the network path to the guard.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone

import httpx

from .inference_connection import load_connection

NAMESPACE = "IDPAgents/Inference"
SOURCES = ("ParentRegion", "LocalZone")
MAX_REQUESTS = 20
MAX_TOKENS = 64
# 64 tokens stream as about 20 KiB, so both limits leave a wide margin.
MAX_STREAM_BYTES = 262_144
SAMPLE_SECONDS = 60.0
PROMPT = (
    "In about 120 words, describe how an invoice moves through capture, profiling "
    "and planning, extraction, validation and export to JSON."
)


def request_body(model_id: str) -> dict:
    """The fixed streaming request that every sample sends."""
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": 17,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model_id.startswith("Qwen/Qwen3"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def _lines(response: httpx.Response, started: float):
    """Yield the stream's lines within the size and time limits of one sample."""
    buffer, total = b"", 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > MAX_STREAM_BYTES or time.perf_counter() - started > SAMPLE_SECONDS:
            raise ValueError("The inference stream exceeded the sample limits")
        *lines, buffer = (buffer + chunk).split(b"\n")
        yield from (line.decode().rstrip("\r") for line in lines)
    yield buffer.decode()


def _sample(client: httpx.Client, url: str, headers: dict, body: dict) -> dict:
    started = time.perf_counter()
    first = last = tokens = None
    with client.stream("POST", url, headers=headers, json=body) as response:
        response.raise_for_status()
        for line in _lines(response, started):
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if any(c.get("delta", {}).get("content") for c in chunk.get("choices", [])):
                last = time.perf_counter()
                first = first or last
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens")
    if first is None or not isinstance(tokens, int):
        raise ValueError("The inference stream returned no tokens")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ttft_ms": round((first - started) * 1000, 1),
        "ttlt_ms": round((last - started) * 1000, 1),
        "completion_tokens": tokens,
    }


def measure(source: str, requests: int = 10, connection=None) -> dict:
    """Send one discarded warm-up request, then `requests` timed requests in sequence."""
    if source not in SOURCES:
        raise ValueError(f"The source must be one of {SOURCES}")
    if type(requests) is not int or not 1 <= requests <= MAX_REQUESTS:
        raise ValueError(f"Measure between 1 and {MAX_REQUESTS} requests")
    connection = connection or load_connection()
    url = connection.base_url + "/chat/completions"
    headers = {"Authorization": f"Bearer {connection.read_token()}"}
    body = request_body(connection.model_id)
    with httpx.Client(
        timeout=httpx.Timeout(60.0, connect=5.0),
        trust_env=False,
        follow_redirects=False,
    ) as client:
        # The warm-up opens the connection, so every timed sample reuses it.
        _sample(client, url, headers, body)
        samples = [_sample(client, url, headers, body) for _ in range(requests)]
    return {
        "source": source,
        "model_id": connection.model_id,
        "max_tokens": MAX_TOKENS,
        "samples": samples,
    }


def check_result(result: dict, source: str, requests: int) -> dict:
    """Validate a measurement, such as the one Run Command returns, before using it."""
    if not isinstance(result, dict):
        raise ValueError(f"The {source} measurement does not match the request")
    samples = result.get("samples")
    if (
        result.get("source") != source
        or result.get("max_tokens") != MAX_TOKENS
        or not isinstance(samples, list)
        or len(samples) != requests
    ):
        raise ValueError(f"The {source} measurement does not match the request")
    now = datetime.now(timezone.utc)
    for sample in samples:
        if not isinstance(sample, dict) or not isinstance(sample.get("timestamp"), str):
            raise ValueError(f"The {source} measurement has an invalid sample")
        times = (sample.get("ttft_ms"), sample.get("ttlt_ms"))
        try:
            stamp = datetime.fromisoformat(sample["timestamp"])
        except ValueError:
            raise ValueError(
                f"The {source} measurement has an invalid sample"
            ) from None
        if (
            not all(type(t) in (int, float) and 0 < t < 240_000 for t in times)
            or times[0] > times[1]
            or type(sample.get("completion_tokens")) is not int
            or not 1 <= sample["completion_tokens"] <= MAX_TOKENS
            or stamp.tzinfo is None
            or not now - timedelta(hours=1) < stamp <= now + timedelta(minutes=5)
        ):
            raise ValueError(f"The {source} measurement has an invalid sample")
    return result


def _rank(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of the samples."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summary(result: dict) -> dict:
    """Median and 90th percentile of both times, and the completion tokens per request."""
    values = {
        key: [s[key] for s in result["samples"]] for key in ("ttft_ms", "ttlt_ms")
    }
    return {
        "source": result["source"],
        "requests": len(result["samples"]),
        **{f"{k}_p50": _rank(v, 0.5) for k, v in values.items()},
        **{f"{k}_p90": _rank(v, 0.9) for k, v in values.items()},
        "completion_tokens": sorted(
            {s["completion_tokens"] for s in result["samples"]}
        ),
    }


def metric_data(results: list[dict]) -> list[dict]:
    """One CloudWatch datum per sample and time, with the measurement source."""
    return [
        {
            "MetricName": name,
            "Dimensions": [{"Name": "Source", "Value": result["source"]}],
            "Timestamp": datetime.fromisoformat(sample["timestamp"]),
            "Value": sample[key],
            "Unit": "Milliseconds",
        }
        for result in results
        for sample in result["samples"]
        for name, key in (
            ("TimeToFirstToken", "ttft_ms"),
            ("TimeToLastToken", "ttlt_ms"),
        )
    ]


def latency_report(results: list[dict]):
    """Render the two summaries side by side as an accessible table."""
    from IPython.display import HTML

    from .progress import _STYLE, _table

    rows = [
        (
            s["source"],
            s["requests"],
            f"{s['ttft_ms_p50']:.1f}",
            f"{s['ttft_ms_p90']:.1f}",
            f"{s['ttlt_ms_p50']:.1f}",
            f"{s['ttlt_ms_p90']:.1f}",
            ", ".join(str(t) for t in s["completion_tokens"]),
        )
        for s in map(summary, results)
    ]
    headings = (
        "Source",
        "Requests",
        "First token p50 (ms)",
        "First token p90 (ms)",
        "Last token p50 (ms)",
        "Last token p90 (ms)",
        "Completion tokens",
    )
    return HTML(
        '<section class="idp-progress" aria-label="Inference latency">'
        f"{_STYLE}<h3>Inference latency</h3>" + _table(headings, rows) + "</section>"
    )


def main(argv: list[str]) -> None:
    """Run Command entry point on the application instance: print one JSON line."""
    if len(argv) != 1 or not argv[0].isascii() or not argv[0].isdigit():
        raise SystemExit("Usage: python -m app.cli latency <requests>")
    print(json.dumps(measure("LocalZone", int(argv[0]))))
