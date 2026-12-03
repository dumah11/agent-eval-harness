"""Re-score saved results with the current metrics and dataset, without calling any model.

Useful after fixing a scoring bug: the agent outputs and tool calls are already saved,
so there is no need to spend time or API credit re-running the models.

    python scripts/rescore.py results/*.json baselines/*.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.metrics import evaluate_case  # noqa: E402
from scripts.run_evals import markdown_table, summarize  # noqa: E402


def main() -> None:
    cases = {c["id"]: c for c in json.loads((ROOT / "evals" / "dataset.json").read_text(encoding="utf-8"))}
    paths = [p for arg in sys.argv[1:] for p in glob.glob(arg)] or glob.glob(str(ROOT / "results" / "*.json"))
    results = []
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "cases" not in data:
            continue
        for row in data["cases"]:
            case = cases.get(row["id"])
            if case:
                row.update(evaluate_case(case, row["output"], row["tools_called"], row.get("error")))
        data["summary"] = summarize(data["summary"]["model"], data["cases"])
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(data)
        print(f"re-scored {path}", file=sys.stderr)
    print(markdown_table(results))


if __name__ == "__main__":
    main()
