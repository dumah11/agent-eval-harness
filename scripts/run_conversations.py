"""Run the multi-turn conversation evals (evals/conversations.json).

    python scripts/run_conversations.py --models mock groq/openai/gpt-oss-20b --delay 3

Each conversation is replayed turn by turn with the full history, and scored on the whole
trajectory plus per-turn checks (see evals.metrics.evaluate_conversation). Results go to
results/conversations/, in the same format as run_evals.py, so compare_baseline.py works on them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import run_conversation  # noqa: E402
from evals.metrics import evaluate_conversation  # noqa: E402
from scripts.run_evals import markdown_table, safe_name, summarize, with_rate_limit_retry  # noqa: E402


def run_model(model: str, cases: list[dict], delay: float = 0.0, prompt: str = "v1") -> dict:
    rows = []
    for case in cases:
        if delay:
            time.sleep(delay)
        user_turns = [t["user"] for t in case["turns"]]
        t0 = time.perf_counter()
        waited = 0.0
        try:
            res, waited = with_rate_limit_retry(
                lambda: run_conversation(user_turns, model, prompt_version=prompt))
            outputs, cost, error = res.outputs, res.cost_usd, None
            turns = [[{"tool": s.tool, "args": s.args} for s in turn] for turn in res.turns]
        except Exception as e:  # keep going if one conversation fails
            outputs, turns, cost, error = [], [], 0.0, repr(e)
        latency = time.perf_counter() - t0 - waited
        scores = evaluate_conversation(case, outputs, turns, error)
        rows.append({"id": case["id"], "category": case["category"],
                     "output": " || ".join(outputs), "outputs": outputs, "turn_tools": turns,
                     "tools_called": [c["tool"] for t in turns for c in t],
                     "latency_s": round(latency, 3), "cost_usd": round(cost, 6),
                     "error": error, **scores})
    label = model if prompt == "v1" else f"{model}@{prompt}"
    return {"summary": summarize(label, rows), "cases": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["mock"])
    p.add_argument("--dataset", default=str(ROOT / "evals" / "conversations.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "conversations"))
    p.add_argument("--prompt", default="v1")
    p.add_argument("--delay", type=float, default=0.0)
    args = p.parse_args()

    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for model in args.models:
        print(f"Running {len(cases)} conversations on {model} (prompt {args.prompt})...", file=sys.stderr)
        r = run_model(model, cases, args.delay, args.prompt)
        suffix = "" if args.prompt == "v1" else f"__{args.prompt}"
        (out / f"{safe_name(model)}{suffix}.json").write_text(
            json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(r)
        for c in r["cases"]:
            if not c["passed"]:
                why = c["violations"] or c["error"] or (f"trajectory={c['trajectory']['score']}, content={c['content_score']}")
                print(f"  FAIL {c['id']}: {why}", file=sys.stderr)

    table = markdown_table(results)
    (out / "comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
