"""Consistent HTTP transport for workshop inference.

The guard on the GPU instance serves HTTP inside the VPC. idp_inference validates its
private address before any request. The transport ignores proxy settings, follows no
redirects and does not retry, so every request reaches only the validated guard.
"""

import asyncio
from contextlib import asynccontextmanager

import httpx
from openai import NOT_GIVEN, AsyncOpenAI

from .inference_connection import load_connection


@asynccontextmanager
async def open_inference_client(connection):
    """Open one client for the validated guard address of the connection."""
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, connect=5.0, read=240.0),
        trust_env=False,
        follow_redirects=False,
    ) as transport:
        async with AsyncOpenAI(
            base_url=connection.base_url,
            api_key=connection.read_token(),
            http_client=transport,
            max_retries=0,
        ) as client:
            yield client


@asynccontextmanager
async def open_vllm_model(*, tools_enabled=True):
    """Open the workshop model. Typed output also requires tools_enabled=True."""
    from strands.models.openai import OpenAIModel

    connection = await asyncio.to_thread(load_connection)
    params = {"temperature": 0}
    # NOT_GIVEN also supports the declared OpenAI SDK 1.x versions.
    # Typed output and AgentSkills supply tools, so retain their SDK definitions.
    if not tools_enabled:
        params["tools"] = NOT_GIVEN
    # Token budgets assume non-thinking output from the workshop model.
    if connection.model_id.startswith(("Qwen/Qwen3", "nvidia/NVIDIA-Nemotron-3-Nano-")):
        params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    async with open_inference_client(connection) as client:
        yield OpenAIModel(
            client=client,
            model_id=connection.model_id,
            stream=False,
            params=params,
        )
