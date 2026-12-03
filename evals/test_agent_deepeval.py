"""DeepEval test suite. Run with:  deepeval test run evals/test_agent_deepeval.py

Set AGENT_MODEL to choose the agent's model (default: mock).
Set OPENAI_API_KEY (or configure another judge) to also run the GEval correctness check.
"""
import json
import os
import sys
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import run_agent  # noqa: E402
from evals.metrics import TrajectoryMetric  # noqa: E402

MODEL = os.getenv("AGENT_MODEL", "mock")
CASES = json.loads((Path(__file__).parent / "dataset.json").read_text(encoding="utf-8"))


def _metrics(case):
    metrics = [TrajectoryMetric(forbidden_tools=case["forbidden_tools"])]
    if os.getenv("OPENAI_API_KEY"):
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCaseParams
        metrics.append(GEval(
            name="Correctness",
            criteria="Is the actual output factually consistent with the expected output, "
                     "and does it follow the shop's refund policy?",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT,
                               LLMTestCaseParams.EXPECTED_OUTPUT],
            threshold=0.7))
    return metrics


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_agent(case):
    result = run_agent(case["input"], MODEL)
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.output,
        expected_output=case["expected_output"],
        tools_called=[ToolCall(name=s.tool, input_parameters=s.args, output=s.result)
                      for s in result.trajectory],
        expected_tools=[ToolCall(name=t) for t in case["expected_tools"]],
    )
    assert_test(test_case, _metrics(case))
