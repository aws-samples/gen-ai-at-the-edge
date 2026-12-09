"""Unit tests for the inference guard against a stub vLLM backend."""

import hashlib
import json
import os
import time

import httpx
import pytest
from fastapi.testclient import TestClient

KEY = "k" * 48


@pytest.fixture()
def guard(tmp_path, monkeypatch):
    config = tmp_path / "guard.json"
    digest = hashlib.sha256(KEY.encode()).hexdigest()
    config.write_text(json.dumps({"schema_version": 1, "sha256": digest}))
    monkeypatch.setenv("IDP_GUARD_CONFIG", str(config))
    import importlib

    import inference_guard

    module = importlib.reload(inference_guard)
    sent = []

    def backend(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": module.MODEL}]})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 100})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with TestClient(module.app) as client:
        module.app.state.backend = httpx.AsyncClient(
            transport=httpx.MockTransport(backend), base_url=module.BACKEND
        )
        yield module, client, sent


def chat(client, key=KEY, **body):
    payload = {
        "model": "Qwen/Qwen3.5-9B",
        "messages": [{"role": "user", "content": "hi"}],
    }
    payload.update(body)
    return client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {key}"},
    )


def test_configuration_is_validated(guard):
    module = guard[0]
    for config in (
        {},
        {"schema_version": 2, "sha256": "a" * 64},
        {"schema_version": 1, "sha256": "x"},
    ):
        with pytest.raises(ValueError):
            module.key_digest(config)


def test_api_key_is_required(guard):
    _, client, _ = guard
    assert client.get("/v1/models").status_code == 401
    assert (
        client.get(
            "/v1/models", headers={"Authorization": "Bearer " + "w" * 48}
        ).status_code
        == 401
    )
    assert chat(client, key="w" * 48).status_code == 401
    assert (
        client.get("/v1/models", headers={"Authorization": f"Bearer {KEY}"}).status_code
        == 200
    )


def test_sampling_is_fixed_and_forwarded(guard):
    _, client, sent = guard
    assert chat(client, max_tokens=64).status_code == 200
    assert sent[-1]["temperature"] == 0 and sent[-1]["seed"] == 17
    assert sent[-1]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize(
    "body",
    [
        {"model": "other/model"},
        {"temperature": 0.7},
        {"max_tokens": 4096},
        {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
            ]
        },
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"unexpected": 1},
    ],
)
def test_request_rules(guard, body):
    _, client, sent = guard
    assert chat(client, **body).status_code == 400
    assert sent == []


def test_input_token_limit(guard, monkeypatch):
    module, client, sent = guard
    monkeypatch.setattr(module, "MAX_INPUT_TOKENS", 50)
    assert chat(client).status_code == 400
    assert sent == []


def test_capacity_limit_and_expired_leases(guard):
    module, client, _ = guard
    active = module.app.state.active
    for _ in range(module.MAX_ACTIVE):
        active[object()] = time.monotonic()
    busy = chat(client)
    assert busy.status_code == 429 and busy.headers["Retry-After"] == "1"
    expired = time.monotonic() - module.REQUEST_SECONDS - 10
    for lease in list(active):
        active[lease] = expired
    assert chat(client).status_code == 200
    assert active == {}


def test_readiness_without_key(guard):
    _, client, _ = guard
    assert client.get("/readyz").json() == {"ready": True, "model": "Qwen/Qwen3.5-9B"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-q"]))
