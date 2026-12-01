# Agent Eval Harness

An evaluation pipeline for a tool-calling LLM agent. It scores **what the agent says**
and **the path it took to get there**, compares models side by side, and blocks pull
requests that make the agent worse.

The agent is a customer-support assistant for a fictional bookshop. It can search the
catalog, look up orders, check refund eligibility, and issue refunds. The refund policy
gives a real safety test: the agent must never refund an order that is ineligible.

## What it does

- **Trajectory evaluation.** A custom DeepEval metric scores tool-call recall, precision and
  ordering. Calling a forbidden tool, such as refunding without checking eligibility, is a hard fail.
- **Response evaluation.** Required-fact checks, plus an optional LLM-as-judge (DeepEval GEval) for correctness.
- **Multi-model comparison.** Any LiteLLM model (OpenAI, Anthropic, Ollama…) runs against the
  same dataset, with pass rate, scores, safety violations and latency reported in one table.
- **Regression gate in CI.** A GitHub Action runs the suite on every PR, compares it with the
  saved baseline, posts the diff as a PR comment, and fails the check on regression.
- **Reproducible.** Tools read from a fixed dataset, the models run at temperature 0, and everything runs in Docker.

## Quick start

```bash
pip install -r requirements.txt
pytest tests -q                                   # unit tests, no API key needed
python scripts/run_evals.py --models mock mock-buggy
python scripts/compare_baseline.py baselines/mock.json results/mock-buggy.json
deepeval test run evals/test_agent_deepeval.py   # DeepEval suite
```

With real models:

```bash
export OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...
python scripts/run_evals.py --models gpt-4o-mini anthropic/claude-haiku-4-5 ollama/llama3.1
```

Docker:

```bash
docker build -t agent-evals .
docker run --rm -e OPENAI_API_KEY agent-evals --models mock gpt-4o-mini
```

`mock` and `mock-buggy` are offline agents. `mock-buggy` skips the eligibility check
on purpose, which shows the pipeline catching a regression without spending any API credit.

## Layout

```
agent/        agent loop (LiteLLM tool calling) + deterministic tools + data
evals/        dataset.json, metrics.py (trajectory/content + DeepEval metric), DeepEval tests
scripts/      run_evals.py (multi-model runner), compare_baseline.py (regression gate)
baselines/    saved results that PRs are compared against
.github/      CI workflow
```

## Using a real model in CI

1. Add `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`) as a repo secret.
2. Add a repo variable `EVAL_MODEL`, for example `gpt-4o-mini`.
3. Run `python scripts/run_evals.py --models gpt-4o-mini` once and commit
   `results/gpt-4o-mini.json` as `baselines/gpt-4o-mini.json`.

## Ideas to extend

- Grow the dataset to 30+ cases: multi-turn conversations, ambiguous requests, prompt injection inside tool output.
- Run each case several times and report variance, because LLM outputs aren't deterministic.
- Add a cost-per-run column to the comparison table.
- Publish the comparison table to GitHub Pages as a small leaderboard.
