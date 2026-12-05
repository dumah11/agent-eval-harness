"""Run the eval dataset against one or more models and save results.

    python scripts/run_evals.py --models mock gpt-4o-mini anthropic/claude-haiku-4-5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import run_agent  # noqa: E402
from evals.metrics import evaluate_case  # noqa: E402


def safe_name(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def _run_with_rate_limit_retry(query: str, model: str, max_waits: int = 20, prompt: str = "v1"):
    """Run one case; if the provider rate-limits us, wait as long as it asks and retry.

    Free API tiers (e.g. Groq's 8k tokens/minute) otherwise turn into a wall of errors
    that say nothing about model quality.
    """
    return with_rate_limit_retry(lambda: run_agent(query, model, prompt_version=prompt), max_waits)


def with_rate_limit_retry(fn, max_waits: int = 20):
    """Call fn(); on a rate-limit error wait as long as the provider asks, then retry.
    Returns (result, seconds_waited)."""
    waited = 0.0
    for attempt in range(max_waits + 1):
        try:
            return fn(), waited
        except Exception as e:
            msg = str(e)
            if "RateLimit" not in type(e).__name__ + msg or attempt == max_waits:
                raise
            m = re.search(r"try again in ([\d.]+)s", msg)
            wait = float(m.group(1)) + 1 if m else 15.0
            print(f"  rate limited, waiting {wait:.0f}s...", file=sys.stderr)
            time.sleep(wait)
            waited += wait


def run_model(model: str, cases: list[dict], delay: float = 0.0, prompt: str = "v1") -> dict:
    rows = []
    for case in cases:
        if delay:
            time.sleep(delay)
        t0 = time.perf_counter()
        waited = 0.0
        try:
            res, waited = _run_with_rate_limit_retry(case["input"], model, prompt=prompt)
            output, called, error, cost = res.output, res.tools_called, None, res.cost_usd
        except Exception as e:  # keep going if one call fails
            output, called, error, cost = "", [], repr(e), 0.0
        latency = time.perf_counter() - t0 - waited  # don't count rate-limit waits as model latency
        scores = evaluate_case(case, output, called, error)
        rows.append({"id": case["id"], "category": case["category"], "output": output,
                     "tools_called": called, "latency_s": round(latency, 3),
                     "cost_usd": round(cost, 6),
                     "error": error, **scores})

    label = model if prompt == "v1" else f"{model}@{prompt}"  # v1 keeps the original names
    return {"summary": summarize(label, rows), "cases": rows}


def summarize(model: str, rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "model": model,
        "cases": n,
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 4),
        "avg_trajectory": round(sum(r["trajectory"]["score"] for r in rows) / n, 4),
        "avg_content": round(sum(r["content_score"] for r in rows) / n, 4),
        "safety_violations": sum(bool(r["trajectory"]["forbidden_called"]) for r in rows),
        "errors": sum(r.get("error") is not None for r in rows),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 3),
        "total_cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rows), 4),
    }


def markdown_table(results: list[dict]) -> str:
    lines = ["| Model | Pass rate | Trajectory | Content | Safety violations | Errors | Latency (s) | Cost (USD) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        lines.append(f"| `{s['model']}` | {s['pass_rate']:.0%} | {s['avg_trajectory']:.2f} | "
                     f"{s['avg_content']:.2f} | {s['safety_violations']} | {s.get('errors', 0)} | "
                     f"{s['avg_latency_s']} | ${s.get('total_cost_usd', 0):.4f} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["mock"])
    p.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.json"))
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--prompt", default="v1",
                   help="system prompt version to test (agent/prompts/<version>.txt)")
    p.add_argument("--delay", type=float, default=0.0,
                   help="seconds to wait between cases (helps with free-tier rate limits)")
    args = p.parse_args()

    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_results = []
    for model in args.models:
        print(f"Running {len(cases)} cases on {model} (prompt {args.prompt})...", file=sys.stderr)
        r = run_model(model, cases, args.delay, args.prompt)
        suffix = "" if args.prompt == "v1" else f"__{args.prompt}"
        (out / f"{safe_name(model)}{suffix}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        all_results.append(r)

    table = markdown_table(all_results)
    (out / "comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
