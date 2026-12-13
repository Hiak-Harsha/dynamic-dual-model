# Contributing to Dynamic Dual-Mode Model Architecture

Thank you for helping improve **dynamic-dual-model**! Contributions across provider adapters, routing heuristics, verification contracts, benchmarks, and docs are welcome.

## Local Development Setup

```powershell
git clone https://github.com/Hiak-Harsha/dynamic-dual-model.git
cd dynamic-dual-model
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # or: source .venv/bin/activate
pip install -r requirements.txt pytest pytest-cov
```

## Verification Before Opening a PR

1. Compile-check and run the full test suite:
   ```powershell
   python -m compileall -q .
   python -m pytest -q
   ```
2. Verify manifest & audit sync (if you modified core modules, sync with `--update` when appropriate):
   ```powershell
   python scripts/verify_audit_sync.py
   ```
3. Run the deterministic smoke check:
   ```powershell
   python scripts/live_api_smoke_test.py --mock
   ```

## Adding a New Provider
1. Implement the `ModelProvider` interface in a new `<name>_provider.py` module (see `ollama_provider.py` or `openai_provider.py`).
2. Register it in `provider_registry.py` (`ProviderRegistry` / `ProviderFactory`).
3. Add contract tests under `tests/`.
