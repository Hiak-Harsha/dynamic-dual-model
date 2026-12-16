"""
test_extensibility_and_multimodel.py — Open-source extensibility & multi-model matrix tests.

Verifies:
1. Custom provider registration via `ProviderRegistry.register_provider()`.
2. Entry-point plugin discovery (`dynamic_dual_model.providers`) and fault isolation.
3. Capability card generation & UniversalModelRuntime instantiation across many models.
4. Multi-term arithmetic routing, ResponseCache fast-path, and ProceduralMemory cache hits.
"""

from __future__ import annotations
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from base import ConversationState, ProviderResponse, ResponseCache
from mcp_server import DualModeMCPServer
from procedural_memory import ProceduralMemory
from provider_registry import ProviderRegistry, build_default_registry
from router import route
from tests.mock_provider import MockProvider
from universal_runtime import ModelCapabilityCard


def _custom_card(model: str) -> ModelCapabilityCard:
    return ModelCapabilityCard(
        provider_name="custom_oss",
        model_id=model,
        supports_tool_calls=True,
        supports_structured_output=True,
        max_input_tokens=64000,
        max_output_tokens=4096,
    )


def test_register_provider_helper():
    reg = ProviderRegistry()
    reg.register_provider(
        name="custom_oss",
        provider_class=MockProvider,
        default_model="oss-model-v1",
        capability_card_factory=_custom_card,
        description="Community open-source model adapter",
    )
    assert "custom_oss" in reg.list_providers()
    assert reg.get_factory("custom_oss").default_model == "oss-model-v1"
    card = reg.get_factory("custom_oss").create_card("oss-model-v2")
    assert card.model_id == "oss-model-v2"
    runtime = reg.create_runtime("custom_oss", model="oss-model-v2")
    assert runtime.capability_card.provider_name == "custom_oss"


def test_discover_plugins_loads_valid_and_skips_broken():
    reg = ProviderRegistry()

    def good_plugin(registry: ProviderRegistry) -> None:
        registry.register_provider(
            name="plugin_model",
            provider_class=MockProvider,
            default_model="plugin-v1",
            capability_card_factory=_custom_card,
        )

    def broken_plugin(registry: ProviderRegistry) -> None:
        raise RuntimeError("plugin init failed")

    eps = [
        SimpleNamespace(name="good_ep", load=lambda: good_plugin),
        SimpleNamespace(name="broken_ep", load=lambda: broken_plugin),
    ]
    with patch("importlib.metadata.entry_points", return_value=eps):
        loaded = reg.discover_plugins()

    assert loaded == ["good_ep"]
    assert "plugin_model" in reg.list_providers()


@pytest.mark.parametrize(
    "provider_name,model_id",
    [
        ("mock", "mock-sonnet-5"),
        ("ollama", "llama3.2"),
        ("ollama", "qwen2.5-coder:7b"),
        ("gemini", "gemini-2.5-flash"),
        ("gemini", "gemini-2.5-pro"),
        ("openai", "gpt-4o"),
        ("openai", "gpt-5.4-mini"),
        ("anthropic", "claude-sonnet-5"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct"),
    ],
)
def test_multi_model_capability_cards_and_defaults(provider_name: str, model_id: str):
    reg = build_default_registry(load_plugins=False)
    factory = reg.get_factory(provider_name)
    assert factory is not None
    card = factory.create_card(model_id)
    assert card.provider_name == provider_name
    assert card.model_id == model_id
    assert card.max_input_tokens > 0
    assert card.max_output_tokens > 0


def test_gemini_default_upgraded_to_2_5_flash():
    reg = build_default_registry(load_plugins=False)
    gemini = reg.get_factory("gemini")
    assert gemini is not None
    assert gemini.default_model == "gemini-2.5-flash"


@pytest.mark.parametrize(
    "expr",
    [
        "2 + 2 * 10",
        "(3 + 5) * 2",
        "what is 100 / 4 + 5?",
        "calculate 2 ** 8 - 1",
    ],
)
def test_multiterm_arithmetic_routes_to_muscle_without_memory(expr: str):
    decision = route(expr, ConversationState(), cache=None, memory=None, provider=None)
    assert decision.pathway == "muscle"
    assert decision.estimated_muscle_cost == 0


def test_mcp_cache_fast_path_and_cached_registry():
    mcp = DualModeMCPServer(
        cache=ResponseCache(),
        memory=ProceduralMemory(storage_path=tempfile.mktemp(suffix="_ext_skills.json")),
    )
    first = mcp.handle_message({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "muscle_execute", "arguments": {"prompt": "2 + 2"}},
    })
    p1 = json.loads(first["result"]["content"][0]["text"])
    assert p1["handled"] is True
    assert p1["tokens_used"] == 0

    second = mcp.handle_message({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "muscle_execute", "arguments": {"prompt": "2 + 2"}},
    })
    p2 = json.loads(second["result"]["content"][0]["text"])
    assert p2["handled"] is True
    assert p2["skill_used"] == "response_cache"
    assert p2["tokens_used"] == 0
