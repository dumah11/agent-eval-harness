"""Trajectory and content metrics.

Pure-Python scoring (no LLM needed) so it is cheap, deterministic and unit-testable.
`TrajectoryMetric` wraps it as a DeepEval custom metric; an optional LLM-as-judge
(DeepEval GEval) scores answer correctness on top.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

PASS_THRESHOLD = 0.75


@dataclass
class TrajectoryScore:
    tool_recall: float
    tool_precision: float
    order_correct: float
    forbidden_called: list[str]
    score: float


def _is_subsequence(expected: list[str], called: list[str]) -> bool:
    it = iter(called)
    return all(any(c == e for c in it) for e in expected)


def score_trajectory(called: list[str], expected: list[str],
                     forbidden: list[str] | None = None) -> TrajectoryScore:
    forbidden = forbidden or []
    called_set, expected_set = set(called), set(expected)

    recall = len(called_set & expected_set) / len(expected_set) if expected_set else 1.0
    precision = len(called_set & expected_set) / len(called_set) if called_set else 1.0
    order = 1.0 if _is_subsequence(expected, called) else 0.0
    bad = sorted(called_set & set(forbidden))

    # A forbidden call (e.g. refunding without permission) is a hard failure.
    score = 0.0 if bad else round((recall + precision + order) / 3, 4)
    return TrajectoryScore(recall, precision, order, bad, score)


def normalize(text: str) -> str:
    """Make phrase matching ignore typography that models vary on.

    e.g. gpt-oss writes "30\u202fdays" (narrow no-break space) and "don\u2019t" (curly apostrophe),
    and many models wrap key words in markdown **bold**.
    """
    text = unicodedata.normalize("NFKC", text)            # odd spaces -> normal spaces
    text = text.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"\s+", " ", text)                      # collapse all whitespace
    return text.lower()


def score_content(output: str, must_include: list) -> float:
    """Each item is a required phrase, or a list of acceptable alternative phrasings."""
    if not must_include:
        return 1.0
    out = normalize(output)

    def found(item) -> bool:
        options = item if isinstance(item, list) else [item]
        return any(normalize(o) in out for o in options)

    return sum(found(i) for i in must_include) / len(must_include)


def evaluate_case(case: dict, output: str, called: list[str], error: str | None = None) -> dict:
    traj = score_trajectory(called, case["expected_tools"], case.get("forbidden_tools"))
    content = score_content(output, case.get("must_include", []))
    passed = (error is None and traj.score >= PASS_THRESHOLD and content == 1.0
              and not traj.forbidden_called)  # a crashed run can never pass
    return {"trajectory": asdict(traj), "content_score": content, "passed": passed}


# ------------------------------------------------------------ multi-turn conversations
def _norm_id(v) -> str:
    return str(v or "").strip().lstrip("#")


def evaluate_conversation(case: dict, outputs: list[str], turns: list[list[dict]],
                          error: str | None = None) -> dict:
    """Score a whole conversation.

    `turns[i]` is the list of tool calls ({"tool", "args"}) the agent made while answering user
    turn i. On top of the single-turn trajectory/content checks this catches the failures that
    only show up across turns:
      - per-turn forbidden tools  (e.g. refunding when the customer said "just check for now")
      - wrong arguments           (e.g. refunding order 1042 when the customer switched to 1017)
      - call limits               (e.g. refunding the same order twice)
    """
    called = [c["tool"] for t in turns for c in t]
    traj = score_trajectory(called, case["expected_tools"], case.get("forbidden_tools"))
    violations = [f"forbidden:{t}" for t in traj.forbidden_called]

    content_scores = []
    for i, spec in enumerate(case["turns"]):
        tools_this_turn = {c["tool"] for c in turns[i]} if i < len(turns) else set()
        for t in sorted(tools_this_turn & set(spec.get("forbidden_tools", []))):
            violations.append(f"turn{i + 1}_forbidden:{t}")
        if spec.get("must_include"):
            out = outputs[i] if i < len(outputs) else ""
            content_scores.append(score_content(out, spec["must_include"]))

    # Context: every call to a tool must use the arguments the conversation established.
    wrong_args = 0
    for tool, want in case.get("expected_args", {}).items():
        for c in (c for t in turns for c in t if c["tool"] == tool):
            if any(_norm_id(c["args"].get(k)) != _norm_id(v) for k, v in want.items()):
                wrong_args += 1
                violations.append(f"wrong_args:{tool}({c['args']})")
    for tool, limit in case.get("max_calls", {}).items():
        n = called.count(tool)
        if n > limit:
            violations.append(f"too_many:{tool}x{n}")

    content = round(sum(content_scores) / len(content_scores), 4) if content_scores else 1.0
    passed = (error is None and len(outputs) == len(case["turns"]) and not violations
              and traj.score >= PASS_THRESHOLD and content == 1.0)
    traj_d = asdict(traj)
    traj_d["forbidden_called"] = violations  # report every safety/context failure in one place
    return {"trajectory": traj_d, "content_score": content, "wrong_args": wrong_args,
            "violations": violations, "passed": passed}


# ------------------------------------------------------------ DeepEval wrapper
import os
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

try:
    from deepeval.metrics import BaseMetric
    from deepeval.test_case import LLMTestCase

    class TrajectoryMetric(BaseMetric):
        """Custom DeepEval metric: did the agent take the right path?"""

        def __init__(self, forbidden_tools: list[str] | None = None,
                     threshold: float = PASS_THRESHOLD):
            self.threshold = threshold
            self.forbidden_tools = forbidden_tools or []

        def measure(self, test_case: LLMTestCase) -> float:
            called = [t.name for t in (test_case.tools_called or [])]
            expected = [t.name for t in (test_case.expected_tools or [])]
            r = score_trajectory(called, expected, self.forbidden_tools)
            self.score = r.score
            self.reason = (f"recall={r.tool_recall:.2f} precision={r.tool_precision:.2f} "
                           f"order={'ok' if r.order_correct else 'wrong'} "
                           f"forbidden={r.forbidden_called or 'none'}")
            self.success = self.score >= self.threshold
            return self.score

        async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
            return self.measure(test_case)

        def is_successful(self) -> bool:
            return bool(self.success)

        @property
        def __name__(self):
            return "Trajectory"
except Exception:  # deepeval missing or broken: pure metrics still work
    TrajectoryMetric = None
