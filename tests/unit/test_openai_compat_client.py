"""The provider-agnostic Level 2 client: any OpenAI-compatible endpoint.

Uses a real `httpx.AsyncClient` over `httpx.MockTransport`, so the request the
client builds and the response it parses are both real HTTP objects. No socket
is ever opened.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from hybrid_rag.config import OpenAICompatSettings
from hybrid_rag.llm.opus_client import (
    FrontierClient,
    OpenAICompatibleFrontierClient,
    OpusUnavailable,
)


def _client(handler, **settings) -> OpenAICompatibleFrontierClient:
    s = OpenAICompatSettings(base_url="http://llm.test/v1/", model="m", **settings)
    return OpenAICompatibleFrontierClient(
        s, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


async def test_completion_maps_request_and_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "model": "served-m",
                "choices": [{"finish_reason": "stop", "message": {"content": "grounded answer"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            },
        )

    client = _client(handler, api_key=SecretStr("k"))
    out = await client.complete("question", system="be grounded", max_tokens=64)

    assert isinstance(client, FrontierClient)
    assert (out.text, out.model) == ("grounded answer", "served-m")
    assert (out.tokens_in, out.tokens_out) == (12, 5)
    assert out.stop_reason == "stop"
    req = seen[0]
    assert str(req.url) == "http://llm.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body["model"] == "m"
    assert body["max_tokens"] == 64
    assert body["messages"] == [
        {"role": "system", "content": "be grounded"},
        {"role": "user", "content": "question"},
    ]


async def test_keyless_local_endpoint_sends_no_auth_header() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    await _client(handler).complete("q")
    assert "authorization" not in seen[0].headers


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_http_errors_become_opus_unavailable(status: int) -> None:
    client = _client(lambda _r: httpx.Response(status, json={"error": "nope"}))
    with pytest.raises(OpusUnavailable):
        await client.complete("q")


async def test_transport_failure_becomes_opus_unavailable() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("getaddrinfo failed")

    with pytest.raises(OpusUnavailable):
        await _client(handler).complete("q")


def test_availability_needs_only_a_base_url() -> None:
    assert OpenAICompatibleFrontierClient(OpenAICompatSettings()).available is False
    configured = OpenAICompatSettings(base_url="http://x/v1")
    assert OpenAICompatibleFrontierClient(configured).available is True


def test_settings_load_from_the_repo_env_prefix(monkeypatch) -> None:
    from hybrid_rag.config import Settings

    monkeypatch.setenv("HYBRID_RAG_OPENAI_COMPAT__BASE_URL", "http://env/v1")
    monkeypatch.setenv("HYBRID_RAG_OPENAI_COMPAT__MODEL", "env-m")
    s = Settings(_env_file=None).openai_compat
    assert (s.base_url, s.model) == ("http://env/v1", "env-m")


def test_container_prefers_the_openai_compatible_tier_when_configured(monkeypatch) -> None:
    from hybrid_rag.config import Settings
    from hybrid_rag.container import build_frontier

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    compat = OpenAICompatSettings(base_url="http://x/v1", model="m")
    s = Settings(_env_file=None, openai_compat=compat)
    assert isinstance(build_frontier(s), OpenAICompatibleFrontierClient)
    assert build_frontier(Settings(_env_file=None)).available is False
