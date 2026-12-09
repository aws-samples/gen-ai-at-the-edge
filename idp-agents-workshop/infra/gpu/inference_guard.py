"""Inference guard: verify the API key and bound requests, then forward to vLLM on loopback.

Run exactly one worker. The guard serves HTTP inside the VPC on port 8080.
"""

import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

MODEL = "Qwen/Qwen3.5-9B"
PREFIX = "/v1"
MAX_ACTIVE = 8  # matches vLLM --max-num-seqs
MAX_BODY = 1024 * 1024
MAX_RESPONSE = 4 * 1024 * 1024
MAX_INPUT_TOKENS = 8192
MAX_OUTPUT_TOKENS = 2048
REQUEST_SECONDS = 240
CONFIG = Path(os.environ.get("IDP_GUARD_CONFIG", "/etc/idp/guard.json"))
BACKEND = "http://127.0.0.1:8000"


def key_digest(config):
    """Return the SHA-256 digest of the API key from a validated configuration."""
    if (
        not isinstance(config, dict)
        or config.keys() != {"schema_version", "sha256"}
        or config["schema_version"] != 1
        or not isinstance(config["sha256"], str)
        or not re.fullmatch(r"[a-f0-9]{64}", config["sha256"])
    ):
        raise ValueError("Invalid guard configuration")
    return config["sha256"]


@asynccontextmanager
async def lifespan(app):
    app.state.digest = key_digest(json.loads(CONFIG.read_text()))
    app.state.active = {}  # lease -> monotonic start time
    async with httpx.AsyncClient(
        base_url=BACKEND,
        trust_env=False,
        timeout=httpx.Timeout(REQUEST_SECONDS, connect=5),
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    ) as client:
        app.state.backend = client
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def authenticate(request):
    headers = request.headers.getlist("authorization")
    if len(headers) != 1 or not re.fullmatch(
        r"Bearer [A-Za-z0-9_-]{32,128}", headers[0]
    ):
        raise HTTPException(401, "Invalid credential")
    supplied = hashlib.sha256(headers[0][7:].encode()).hexdigest()
    if not hmac.compare_digest(supplied, request.app.state.digest):
        raise HTTPException(401, "Invalid credential")


def validate_body(body):
    allowed = {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "seed",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "stop",
        "chat_template_kwargs",
    }
    if (
        not isinstance(body, dict)
        or body.keys() - allowed
        or body.get("model") != MODEL
    ):
        raise HTTPException(400, "Unsupported model or request fields")
    if body.get("chat_template_kwargs", {"enable_thinking": False}) != {
        "enable_thinking": False
    }:
        raise HTTPException(400, "Thinking overrides are not permitted")
    for field, expected in (("temperature", 0), ("top_p", 1), ("seed", 17)):
        if field in body and (
            type(body[field]) not in (int, float) or body[field] != expected
        ):
            raise HTTPException(400, "Sampling settings are fixed for the workshop")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise HTTPException(400, "Supply only one output budget")
    limit = body.get("max_tokens", body.get("max_completion_tokens", 2048))
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT_TOKENS:
        raise HTTPException(400, "Output budget must be 1..2048 tokens")
    if type(body.get("stream", False)) is not bool:
        raise HTTPException(400, "Invalid streaming flag")
    if "stream_options" in body and (
        not isinstance(body["stream_options"], dict)
        or body["stream_options"].keys() - {"include_usage"}
        or type(body["stream_options"].get("include_usage", False)) is not bool
    ):
        raise HTTPException(400, "Invalid streaming options")
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise HTTPException(400, "Expected 1..128 text messages")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.keys()
            - {"role", "content", "name", "tool_calls", "tool_call_id"}
            or message.get("role") not in {"system", "user", "assistant", "tool"}
        ):
            raise HTTPException(400, "Invalid text message")
        content = message.get("content")
        if isinstance(content, list):
            if not content or any(
                not isinstance(part, dict)
                or set(part) != {"type", "text"}
                or part["type"] != "text"
                or not isinstance(part["text"], str)
                for part in content
            ):
                raise HTTPException(400, "Only text content is permitted")
        elif not isinstance(content, str):
            if (
                content is not None
                or message["role"] != "assistant"
                or not message.get("tool_calls")
            ):
                raise HTTPException(400, "Only text content is permitted")
    if "tools" in body and (
        not isinstance(body["tools"], list)
        or len(body["tools"]) > 32
        or any(
            not isinstance(tool, dict) or tool.get("type") != "function"
            for tool in body["tools"]
        )
    ):
        raise HTTPException(400, "Expected at most 32 function tools")
    result = dict(body)
    result.pop("max_completion_tokens", None)
    result.update(
        max_tokens=limit,
        temperature=0,
        top_p=1,
        seed=17,
        chat_template_kwargs={"enable_thinking": False},
    )
    return result


async def read_body(request):
    if (
        request.query_params
        or request.headers.get("content-encoding", "identity") != "identity"
    ):
        raise HTTPException(
            400, "Query parameters and compressed bodies are not supported"
        )
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip()
        != "application/json"
    ):
        raise HTTPException(415, "Expected application/json")
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_BODY:
            raise HTTPException(413, "Request body is too large")
    try:

        def invalid_constant(value):
            raise ValueError("Nonfinite JSON number")

        return validate_body(json.loads(data, parse_constant=invalid_constant))
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None


async def backend_models(request):
    response = await request.app.state.backend.get("/v1/models", timeout=5)
    response.raise_for_status()
    models = response.json()
    if MODEL not in [item.get("id") for item in models.get("data", [])]:
        raise ValueError("Expected model is absent")
    return {
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "owned_by": "workshop"}],
    }


@app.get("/readyz")
async def readiness(request: Request):
    try:
        await backend_models(request)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Runtime is not ready") from None
    return {"ready": True, "model": MODEL}


@app.get(PREFIX + "/models")
async def models(request: Request):
    authenticate(request)
    if request.query_params:
        raise HTTPException(400, "Query parameters are not supported")
    await readiness(request)
    return await backend_models(request)


async def count_tokens(client, body):
    token_body = {
        key: body[key]
        for key in (
            "model",
            "messages",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "chat_template_kwargs",
        )
        if key in body
    }
    token_body["add_generation_prompt"] = True
    response = await client.post("/tokenize", json=token_body, timeout=15)
    if response.status_code in (400, 422):
        raise HTTPException(400, "Invalid messages or tool schema")
    response.raise_for_status()
    count = response.json().get("count")
    if type(count) is not int or count < 0:
        raise ValueError("Invalid tokenizer response")
    if count > MAX_INPUT_TOKENS:
        raise HTTPException(
            400, "Input exceeds 8192 tokens including template and tools"
        )


@app.post(PREFIX + "/chat/completions")
async def chat(request: Request):
    authenticate(request)
    state = request.app.state
    active = state.active
    now = time.monotonic()
    # A stream that never starts cannot release its slot, so reclaim expired leases.
    for lease, started in list(active.items()):
        if now - started > REQUEST_SECONDS + 5:
            del active[lease]
    if len(active) >= MAX_ACTIVE:
        raise HTTPException(
            429, "Inference capacity is busy", headers={"Retry-After": "1"}
        )
    lease = object()
    active[lease] = now

    def release():
        active.pop(lease, None)

    upstream = None
    handed_to_stream = False
    deadline = time.monotonic() + REQUEST_SECONDS
    client = state.backend
    try:
        async with asyncio.timeout_at(
            asyncio.get_running_loop().time() + REQUEST_SECONDS
        ):
            body = await read_body(request)
            await readiness(request)
            await count_tokens(client, body)
            upstream = await client.send(
                client.build_request("POST", "/v1/chat/completions", json=body),
                stream=True,
            )
            if upstream.status_code != 200:
                status = 400 if upstream.status_code in (400, 422) else 503
                raise HTTPException(status, "Inference request could not be completed")
            if not body.get("stream", False):
                data = bytearray()
                async for chunk in upstream.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > MAX_RESPONSE:
                        raise ValueError("Oversized backend response")
                return Response(
                    bytes(data),
                    media_type="application/json",
                    headers={"Cache-Control": "no-store"},
                )

            async def chunks():
                size = 0
                try:
                    async with asyncio.timeout(max(0, deadline - time.monotonic())):
                        async for chunk in upstream.aiter_bytes():
                            size += len(chunk)
                            if size > MAX_RESPONSE:
                                return
                            yield chunk
                finally:
                    release()
                    await asyncio.shield(upstream.aclose())

            handed_to_stream = True
            return StreamingResponse(
                chunks(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )
    except TimeoutError:
        raise HTTPException(504, "Inference deadline exceeded") from None
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Inference service is unavailable") from None
    finally:
        if not handed_to_stream:
            release()
            if upstream is not None:
                await asyncio.shield(upstream.aclose())
