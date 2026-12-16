"""
multi_model_matrix.py — Multi-Model Evaluation & Capability Matrix Runner.

Allows open-source users and contributors to test routing, deterministic
Muscle Memory, capability cards, and (optionally) live inference across many
providers and models in one command.

Usage:
  python scripts/multi_model_matrix.py
  python scripts/multi_model_matrix.py --live --providers ollama gemini
"""

from __future__ import annotations
import argparse
import os
import sys
import time
from typing import List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from base import ConversationState, ResponseCache
from execution_state import ExecutionState
from muscle_engine import MuscleExecutor
from procedural_memory import ProceduralMemory
from provider_registry import build_default_registry
from router import route

DEFAULT_MODEL_MATRIX: List[Tuple[str, str]] = [
    ("mock", "mock-sonnet-5"),
    ("ollama", "llama3.2"),
    ("gemini", "gemini-2.5-flash"),
    ("gemini", "gemini-2.5-pro"),
    ("openai", "gpt-4o"),
    ("openai", "gpt-5.4-mini"),
    ("anthropic", "claude-sonnet-5"),
    ("openrouter", "meta-llama/llama-3.3-70b-instruct"),
]

SAMPLE_PROMPTS = [
    "hi",
    "2 + 2 * 10",
    "validate json: {\"status\": \"ok\", \"count\": 3}",
    "delete production_db.sql",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Dynamic Dual-Mode across multiple providers & models.")
    parser.add_argument("--live", action="store_true", help="Run a live muscle_memory_reply check on available providers.")
    parser.add_argument("--providers", nargs="*", default=None, help="Filter to specific provider names.")
    args = parser.parse_args()

    registry = build_default_registry(load_plugins=True)
    memory = ProceduralMemory(
        storage_path=os.path.join(REPO_ROOT, "skills.json"),
        seed_path=os.path.join(REPO_ROOT, "seed_skills.json"),
    )
    cache = ResponseCache()
    executor = MuscleExecutor(provider=None, memory=memory, cache=cache)

    print("=== Dynamic Dual-Mode Multi-Model Matrix ===")
    print(f"Registered providers: {', '.join(registry.list_providers())}")
    print(f"Available right now : {', '.join(registry.list_available())}\n")

    for provider_name, model_id in DEFAULT_MODEL_MATRIX:
        if args.providers and provider_name not in args.providers:
            continue
        factory = registry.get_factory(provider_name)
        if factory is None:
            print(f"[SKIP] {provider_name}:{model_id} (not registered)")
            continue
        card = factory.create_card(model_id)
        avail = factory.is_available()
        status = factory.status_label()
        print(
            f"- {provider_name:10s} | {model_id:35s} | {status:28s} | "
            f"tools={card.supports_tool_calls} thinking={card.supports_thinking} "
            f"max_in={card.max_input_tokens}"
        )
        if args.live and avail and provider_name != "mock":
            try:
                t0 = time.perf_counter()
                prov = factory.create(model=model_id)
                resp = prov.muscle_memory_reply("Say 'ok' in one word.")
                dt = (time.perf_counter() - t0) * 1000
                print(f"    -> LIVE OK ({dt:.0f}ms): {resp.text.strip()[:60]!r}")
            except Exception as e:
                print(f"    -> LIVE ERR: {e}")

    print("\n=== Deterministic Routing & 0-Token Muscle Check ===")
    for prompt in SAMPLE_PROMPTS:
        d = route(prompt, ConversationState(), cache=cache, memory=memory, provider=None)
        out = ""
        if d.pathway == "muscle" and d.procedure_match:
            res = executor.execute(prompt, ExecutionState(objective=prompt), decision=d, conv_state=ConversationState())
            out = f" -> {res.text.splitlines()[0][:50]}"
        print(f"- {prompt!r:48s} | pathway={d.pathway:10s} | risk={d.risk:6s}{out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
