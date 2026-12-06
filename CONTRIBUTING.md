# Contributing to nix-brain

Thanks for helping. nix-brain is an early preview of a small, local, readable memory engine for LLM personas.

## Setup
```bash
git clone https://github.com/osimodev/nix-brain && cd nix-brain
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"          # add ".[bge]" for the real embedding model
python -m pytest -q               # offline, uses the dependency-free hash embedder
python examples/quickstart.py --hash
```

For real semantic recall and the benchmark: `pip install -e ".[bge]"`, `python scripts/download_model.py`, then
`python benchmarks/locomo/run_locomo.py --limit 1`.

## Ground rules
* **No personal data, ever.** No real names, emails, hostnames, tokens, chat logs or memories in code, tests, fixtures or docs.
  Test data is invented (see `examples/synthetic_memories.json`).
* **Local and token-free.** No telemetry and no network calls on the recall path. The only downloads are the optional embedding model and the benchmark dataset.
* **Keep it model-agnostic.** Anything that needs an LLM takes a `generate(system, user, max_tokens)` callable.
* **Benchmarks must be honest.** Report real numbers from a real run, say which embedder and split you used, and never edit old results. If a change doesn't improve the scores, say so.
* Add a test for every behaviour change. Tests must pass without downloading a model.
* Keep dependencies small (numpy required; onnxruntime and tokenizers optional).

## Pull requests
Small and focused. Say what the change does to recall (before and after, ideally on the synthetic set and one LoCoMo conversation).
By contributing you agree your work is released under the MIT licence.

## Support line
The closing line of the README stays as is: "If you install it and enjoy it, don't buy us a coffee, just watch one of our YouTube videos in full at https://www.youtube.com/@jnjaistudio".
