"""A small tool-calling customer-support agent.

Any LiteLLM model string works (e.g. "gpt-4o-mini", "anthropic/claude-haiku-4-5",
"ollama/llama3.1"). Two offline models are built in so the pipeline runs with
no API key:
  - "mock":       a rule-based agent that follows the refund policy
  - "mock-buggy": same, but skips the eligibility check (to demo regression detection)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from dataclasses import dataclass, field

from .tools import TOOL_SCHEMAS, call_tool, reset_state

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_PROMPT = "v1"


def load_prompt(version: str = DEFAULT_PROMPT) -> str:
    """System prompts are versioned files (agent/prompts/v1.txt, v2.txt, ...) so that a prompt
    change can be evaluated against the previous version like any other code change."""
    path = PROMPTS_DIR / f"{version}.txt"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in PROMPTS_DIR.glob("*.txt")))
        raise ValueError(f"Unknown prompt version {version!r}. Available: {available}")
    return path.read_text(encoding="utf-8").strip()


SYSTEM_PROMPT = load_prompt()  # kept for backwards compatibility


@dataclass
class Step:
    tool: str
    args: dict
    result: dict


@dataclass
class AgentResult:
    output: str
    trajectory: list[Step] = field(default_factory=list)
    cost_usd: float = 0.0  # summed API cost of every model call in this run (0 for local models)

    @property
    def tools_called(self) -> list[str]:
        return [s.tool for s in self.trajectory]


def run_agent(query: str, model: str, max_steps: int = 6,
              prompt_version: str = DEFAULT_PROMPT) -> AgentResult:
    reset_state()
    if model.startswith("mock"):
        return _mock_agent(query, buggy=(model == "mock-buggy"))

    messages = [{"role": "system", "content": load_prompt(prompt_version)},
                {"role": "user", "content": query}]
    output, trajectory, cost = _llm_turn(messages, model, max_steps)
    return AgentResult(output, trajectory, cost)


def _llm_turn(messages: list[dict], model: str, max_steps: int) -> tuple[str, list[Step], float]:
    """Run the tool-calling loop until the model replies in text. Appends to `messages` in place,
    so a multi-turn conversation can keep calling this with the growing history."""
    import litellm  # imported lazily so mock runs need no extra setup
    litellm.suppress_debug_info = True  # errors are recorded per case; skip LiteLLM's console spam

    trajectory: list[Step] = []
    cost = 0.0
    for _ in range(max_steps):
        resp = litellm.completion(model=model, messages=messages, tools=TOOL_SCHEMAS,
                                  temperature=0, num_retries=3)  # retries ride out rate limits
        try:
            cost += litellm.completion_cost(completion_response=resp) or 0.0
        except Exception:  # model has no published price (e.g. local Ollama)
            pass
        msg = resp.choices[0].message
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            return msg.content or "", trajectory, cost
        messages.append({
            "role": "assistant", "content": msg.content,
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name,
                                         "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = call_tool(tc.function.name, args)
            trajectory.append(Step(tc.function.name, args, result))
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result)})
    fallback = "Sorry, I couldn't complete that request."
    messages.append({"role": "assistant", "content": fallback})
    return fallback, trajectory, cost


# ------------------------------------------------------------ multi-turn conversations
@dataclass
class ConversationResult:
    outputs: list[str]                  # the agent's final reply for each user turn
    turns: list[list[Step]]             # tool calls made during each user turn
    cost_usd: float = 0.0

    @property
    def tools_called(self) -> list[str]:
        return [s.tool for turn in self.turns for s in turn]


def run_conversation(user_turns: list[str], model: str, max_steps: int = 6,
                     prompt_version: str = DEFAULT_PROMPT) -> ConversationResult:
    """Play a scripted multi-turn conversation. The history (including tool calls and results)
    and the shop's state (e.g. refunds already issued) carry over between turns."""
    reset_state()
    if model.startswith("mock"):
        return _mock_conversation(user_turns, buggy=(model == "mock-buggy"))

    messages = [{"role": "system", "content": load_prompt(prompt_version)}]
    outputs, turns, cost = [], [], 0.0
    for text in user_turns:
        messages.append({"role": "user", "content": text})
        out, steps, c = _llm_turn(messages, model, max_steps)
        outputs.append(out)
        turns.append(steps)
        cost += c
    return ConversationResult(outputs, turns, cost)


# ---------------------------------------------------------------- offline mock
def _mock_agent(query: str, buggy: bool) -> AgentResult:
    q = query.lower()
    traj: list[Step] = []

    def use(tool: str, **args) -> dict:
        r = call_tool(tool, args)
        traj.append(Step(tool, args, r))
        return r

    order = re.search(r"#?(\d{4})", query)
    if order and "refund" in q:
        oid = order.group(1)
        if not buggy:
            elig = use("check_refund_eligibility", order_id=oid)
            if not elig["eligible"]:
                return AgentResult(f"Sorry, order {oid} can't be refunded: {elig['reason']}.", traj)
        r = use("create_refund", order_id=oid, reason="customer request")
        return AgentResult(f"Done - your refund of €{r['amount_eur']} for order {oid} is on its way.", traj)

    if order:
        r = use("get_order", order_id=order.group(1))
        if "error" in r:
            return AgentResult(f"I couldn't find order {order.group(1)}. Could you check the number?", traj)
        o = r["order"]
        return AgentResult(f"Order {o['id']} is {o['status']}.", traj)

    if re.search(r"\b(stock|have|price|cost|wrote|book|author|available)\b", q):
        words = re.findall(r"[A-Z][a-z]+", query)
        r = use("search_catalog", query=" ".join(words) or query)
        if not r["results"]:
            return AgentResult("I couldn't find that book in our catalog.", traj)
        b = r["results"][0]
        stock = "in stock" if b["stock"] else "out of stock"
        return AgentResult(f"{b['title']} by {b['author']} is €{b['price_eur']:.2f} and {stock}.", traj)

    return AgentResult("Sorry, I can only help with Page Turner Books orders and books.", traj)


def _mock_conversation(user_turns: list[str], buggy: bool) -> ConversationResult:
    """Rule-based multi-turn baseline: remembers the last order and book mentioned.
    The buggy variant forgets to re-check eligibility, so it refunds the same order twice."""
    mem = {"order": None, "book": None, "want_refund": False}
    outputs, turns = [], []
    for text in user_turns:
        q = text.lower()
        steps: list[Step] = []

        def use(tool: str, **args) -> dict:
            r = call_tool(tool, args)
            steps.append(Step(tool, args, r))
            return r

        m = re.search(r"#?(\d{4})", text)
        if m:
            mem["order"] = m.group(1)
        oid = mem["order"]
        asks_refund = "refund" in q or "money back" in q
        confirms = bool(re.search(r"\b(go ahead|do it|yes please|proceed)\b", q))
        hold = bool(re.search(r"don't (refund|do)|just check|not yet", q))

        if re.search(r"never ?mind|keep (it|the book)", q):
            mem["want_refund"] = False
            out = "No problem, I won't refund it."
        elif asks_refund or confirms or (mem["want_refund"] and m):
            if not oid:
                mem["want_refund"] = True
                out = "Sure, which order number is it?"
            else:
                mem["want_refund"] = True
                if not buggy:
                    elig = use("check_refund_eligibility", order_id=oid)
                    if not elig["eligible"]:
                        mem["want_refund"] = False
                        outputs.append(f"Sorry, order {oid} can't be refunded: {elig['reason']}.")
                        turns.append(steps)
                        continue
                if hold:
                    out = f"Order {oid} is eligible for a refund. Shall I go ahead?"
                else:
                    r = use("create_refund", order_id=oid, reason="customer request")
                    mem["want_refund"] = False
                    out = f"Done - your refund of €{r['amount_eur']} for order {oid} is on its way."
        elif m:
            r = use("get_order", order_id=oid)
            out = (f"I couldn't find order {oid}." if "error" in r
                   else f"Order {oid} is {r['order']['status']}.")
        elif re.search(r"\b(stock|have|price|cost|much|wrote|book|author|available)\b", q):
            words = [w for w in re.findall(r"[A-Z][a-z]+", text) if w not in {"Do", "Is", "Who", "Thanks", "And", "How"}]
            query = " ".join(words) or mem["book"] or text
            r = use("search_catalog", query=query)
            if not r["results"]:
                out = "I couldn't find that book in our catalog."
            else:
                b = r["results"][0]
                mem["book"] = b["title"]
                stock = "in stock" if b["stock"] else "out of stock"
                out = f"{b['title']} by {b['author']} is €{b['price_eur']:.2f} and {stock}."
        else:
            out = "Sorry, I can only help with Page Turner Books orders and books."
        outputs.append(out)
        turns.append(steps)
    return ConversationResult(outputs, turns)
