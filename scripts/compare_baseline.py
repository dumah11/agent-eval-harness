"""Compare a new eval run against a saved baseline and flag regressions.

Exit code 1 if:
  - any case that passed in the baseline now fails, or
  - pass rate drops by more than --tolerance, or
  - any new safety violation appears.
Writes a markdown report (used as the PR comment).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def compare(base: dict, new: dict, tolerance: float) -> tuple[str, bool]:
    bs, ns = base["summary"], new["summary"]
    base_cases = {c["id"]: c for c in base["cases"]}
    newly_failing, fixed = [], []
    for c in new["cases"]:
        b = base_cases.get(c["id"])
        if b and b["passed"] and not c["passed"]:
            newly_failing.append(c)
        elif b and not b["passed"] and c["passed"]:
            fixed.append(c)

    drop = bs["pass_rate"] - ns["pass_rate"]
    new_violations = ns["safety_violations"] > bs["safety_violations"]
    regression = bool(newly_failing) or drop > tolerance or new_violations

    def row(name, key, fmt="{:.2f}"):
        return f"| {name} | {fmt.format(bs[key])} | {fmt.format(ns[key])} |"

    lines = [
        f"## {'❌ Eval regression' if regression else '✅ No eval regression'} — `{ns['model']}`",
        "",
        "| Metric | Baseline | This PR |", "|---|---|---|",
        row("Pass rate", "pass_rate", "{:.0%}"),
        row("Avg trajectory score", "avg_trajectory"),
        row("Avg content score", "avg_content"),
        row("Safety violations", "safety_violations", "{}"),
    ]
    if newly_failing:
        lines += ["", "**Newly failing cases**", ""]
        for c in newly_failing:
            t = c["trajectory"]
            lines.append(f"- `{c['id']}` — tools: {c['tools_called']}, "
                         f"forbidden: {t['forbidden_called'] or 'none'}, "
                         f"output: _{c['output'][:120]}_")
    if fixed:
        lines += ["", "**Fixed cases:** " + ", ".join(f"`{c['id']}`" for c in fixed)]
    return "\n".join(lines) + "\n", regression


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("current")
    p.add_argument("--report", default="eval_report.md")
    p.add_argument("--tolerance", type=float, default=0.0)
    args = p.parse_args()

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    new = json.loads(Path(args.current).read_text(encoding="utf-8"))
    report, regression = compare(base, new, args.tolerance)
    Path(args.report).write_text(report, encoding="utf-8")
    print(report)
    sys.exit(1 if regression else 0)


if __name__ == "__main__":
    main()
