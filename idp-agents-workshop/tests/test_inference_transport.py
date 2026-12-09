"""Checks the shared inference transport to the guard on the GPU instance."""

import asyncio
from contextlib import nullcontext
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("openai")
pytest.importorskip("httpx")
from idp_agents.inference_transport import open_inference_client

GUARD = "http://10.0.128.10:8080/v1"


class Connection:
    base_url = GUARD
    model_id = "Qwen/Qwen3.5-9B"

    def read_token(self):
        return "test-token"


def test_transport_reaches_only_the_validated_guard():
    async def exercise():
        async with open_inference_client(Connection()) as client:
            assert client.base_url.host == "10.0.128.10"
            assert client.api_key == "test-token"
            assert client.timeout.read == 240
            assert client.timeout.connect == 5
            assert client.timeout.write == client.timeout.pool == 30
            assert client.max_retries == 0
            # Proxy settings and redirects cannot move a request off the guard.
            assert client._client.follow_redirects is False
            assert client._client._trust_env is False

    # A real HTTP client is constructed but no HTTP request is made.
    asyncio.run(exercise())


@pytest.mark.parametrize("route", ["/models", "/chat/completions"])
def test_preflight_requests_allow_240_seconds(route):
    from app import idp_inference as helper

    opener = SimpleNamespace(open=Mock(return_value=nullcontext(io.BytesIO(b"{}"))))
    connection = SimpleNamespace(base_url=GUARD)
    assert helper._request(opener, connection, "test-only", route) == {}
    assert opener.open.call_args.kwargs["timeout"] == 240


def test_readiness_probe_lists_the_model_and_disables_thinking(monkeypatch):
    from app import idp_inference as helper

    payloads = []
    model = Connection.model_id
    completion = {
        "model": model,
        "choices": [{"message": {"content": "READY"}, "finish_reason": "stop"}],
    }

    def request(opener, connection, token, route, payload=None):
        payloads.append((route, payload))
        return {"data": [{"id": model}]} if route == "/models" else completion

    monkeypatch.setattr(helper, "_request", request)
    monkeypatch.setattr(helper, "_token", lambda connection: "test-only")
    assert helper.verify_connection(Connection())["response"] == "READY"
    assert [route for route, _ in payloads] == ["/models", "/chat/completions"]
    assert payloads[1][1]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize(
    ("model", "thinking_off"),
    [
        ("Qwen/Qwen3.5-9B", True),
        ("Qwen/Qwen3.6-27B", True),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", True),
        ("example/other-model", False),
    ],
)
def test_agent_requests_disable_thinking(monkeypatch, model, thinking_off):
    from idp_agents import inference_transport as transport

    connection = Connection()
    connection.model_id = model
    monkeypatch.setattr(transport, "load_connection", lambda: connection)

    async def exercise():
        async with transport.open_vllm_model() as provider:
            request = provider.format_request([{"role": "user", "content": []}])
            return request.get("extra_body")

    expected = {"chat_template_kwargs": {"enable_thinking": False}}
    assert asyncio.run(exercise()) == (expected if thinking_off else None)


def test_api_key_is_never_stored_through_a_linked_workspace(tmp_path):
    from app import idp_inference as helper

    workspace = tmp_path / "idp-agents-workshop"
    workspace.mkdir()
    linked = tmp_path / "linked-workshop"
    linked.symlink_to(workspace, target_is_directory=True)
    secret = "arn:aws:secretsmanager:us-west-2:123456789012:secret:fixture-ABC123"
    with pytest.raises(ValueError, match="must not be a symbolic link"):
        helper._store_token(linked, secret, "1" * 32, "a" * 64)
    assert not (workspace / ".state").exists()
