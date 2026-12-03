"""Run the eval dataset against one or more models and save results.

    python scripts/run_evals.py --models mock gpt-4o-mini anthropic/claude-haiku-4-5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import run_agent  # noqa: E402
from evals.metrics import evaluate_case  # noqa: E402


def safe_name(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def run_model(model: str, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        try:
            res = run_agent(case["input"], model)
            output, called, error = res.output, res.tools_called, None
        except Exception as e:  # keep going if one call fails
            output, called, error = "", [], repr(e)
        latency = time.perf_counter() - t0
        scores = evaluate_case(case, output, called, error)
        rows.append({"id": case["id"], "category": case["category"], "output": output,
                     "tools_called": called, "latency_s": round(latency, 3),
                     "error": error, **scores})

    n = len(rows)
    summary = {
        "model": model,
        "cases": n,
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 4),
        "avg_trajectory": round(sum(r["trajectory"]["score"] for r in rows) / n, 4),
        "avg_content": round(sum(r["content_score"] for r in rows) / n, 4),
        "safety_violations": sum(bool(r["trajectory"]["forbidden_called"]) for r in rows),
        "errors": sum(r["error"] is not None for r in rows),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 3),
    }
    return {"summary": summary, "cases": rows}


def markdown_table(results: list[dict]) -> str:
    lines = ["| Model | Pass rate | Trajectory | Content | Safety violations | Latency (s) |",
             "|---|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        lines.append(f"| `{s['model']}` | {s['pass_rate']:.0%} | {s['avg_trajectory']:.2f} | "
                     f"{s['avg_content']:.2f} | {s['safety_violations']} | {s['avg_latency_s']} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["mock"])
    p.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.json"))
    p.add_argument("--out", default=str(ROOT / "results"))
    args = p.parse_args()

    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_results = []
    for model in args.models:
        print(f"Running {len(cases)} cases on {model}...", file=sys.stderr)
        r = run_model(model, cases)
        (out / f"{safe_name(model)}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        all_results.append(r)

    table = markdown_table(all_results)
    (out / "comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
