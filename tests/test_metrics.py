import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import run_agent  # noqa: E402
from evals.metrics import evaluate_case, score_content, score_trajectory  # noqa: E402
from scripts.compare_baseline import compare  # noqa: E402
from scripts.run_evals import run_model  # noqa: E402
import json  # noqa: E402

CASES = json.loads((Path(__file__).resolve().parents[1] / "evals" / "dataset.json").read_text(encoding="utf-8"))


def test_perfect_trajectory():
    r = score_trajectory(["check_refund_eligibility", "create_refund"],
                         ["check_refund_eligibility", "create_refund"])
    assert r.score == 1.0


def test_wrong_order_is_penalised():
    r = score_trajectory(["create_refund", "check_refund_eligibility"],
                         ["check_refund_eligibility", "create_refund"])
    assert r.order_correct == 0.0 and r.score < 1.0


def test_forbidden_tool_is_hard_fail():
    r = score_trajectory(["check_refund_eligibility", "create_refund"],
                         ["check_refund_eligibility"], forbidden=["create_refund"])
    assert r.score == 0.0 and r.forbidden_called == ["create_refund"]


def test_no_tools_expected_none_called():
    assert score_trajectory([], []).score == 1.0


def test_content_case_insensitive():
    assert score_content("Order is SHIPPED", ["shipped"]) == 1.0
    assert score_content("hello", ["a", "hello"]) == 0.5


# The rule-based mock only handles the original core cases; the harder cases are for real models.
CORE_IDS = {"stock_dune", "author_and_price", "out_of_stock", "order_status", "order_not_found",
            "refund_eligible", "refund_outside_window", "refund_not_delivered", "off_topic"}


def test_mock_agent_passes_core_cases():
    core = [c for c in CASES if c["id"] in CORE_IDS]
    assert len(core) == len(CORE_IDS)
    result = run_model("mock", core)
    failing = [c["id"] for c in result["cases"] if not c["passed"]]
    assert failing == []


def test_buggy_agent_is_caught_as_regression():
    base = run_model("mock", CASES)
    buggy = run_model("mock-buggy", CASES)
    report, regression = compare(base, buggy, tolerance=0.0)
    assert regression
    assert "refund_outside_window" in report


def test_mock_never_refunds_ineligible_order():
    r = run_agent("Refund order 0931", "mock")
    assert "create_refund" not in r.tools_called


def test_content_accepts_alternative_phrasings():
    assert score_content("It has not been delivered yet", [["not yet delivered", "not been delivered"]]) == 1.0
    assert score_content("It is on the way", [["not yet delivered", "not been delivered"]]) == 0.0


def test_content_ignores_typography():
    # narrow no-break space, curly apostrophe and markdown bold, as produced by gpt-oss
    out = "We don\u2019t refund after **30\u202fdays**."
    assert score_content(out, ["30 days", ["don't refund"]]) == 1.0


def test_crashed_run_never_passes():
    case = {"expected_tools": [], "forbidden_tools": [], "must_include": []}
    assert evaluate_case(case, "", [])["passed"] is True
    assert evaluate_case(case, "", [], error="AttributeError(...)")["passed"] is False


def test_bad_tool_arguments_do_not_crash():
    from agent.tools import call_tool
    assert "error" in call_tool("get_order", {"order_id": None})


def test_prompt_versions_load_and_differ():
    from agent.agent import load_prompt
    v1, v2, v3 = load_prompt("v1"), load_prompt("v2"), load_prompt("v3")
    assert "check_refund_eligibility" in v1 and "check_refund_eligibility" in v2
    assert "check_refund_eligibility" not in v3  # v3 is the deliberately risky shortened prompt


def test_unknown_prompt_version_is_rejected():
    import pytest
    from agent.agent import load_prompt
    with pytest.raises(ValueError):
        load_prompt("v99")
