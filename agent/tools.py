"""Deterministic tool backends for the Page Turner Books support agent.

Tools read from a fixed JSON dataset so every eval run is reproducible:
the only source of variation is the model, which is what we want to measure.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

DATA = json.loads((Path(__file__).parent / "data.json").read_text(encoding="utf-8"))
TODAY = date.fromisoformat(DATA["today"])

# Refunds issued during a run. Reset per case so cases stay independent.
REFUNDS_ISSUED: list[str] = []


def reset_state() -> None:
    REFUNDS_ISSUED.clear()


def search_catalog(query: str) -> dict:
    q = query.lower()
    hits = [
        b for b in DATA["catalog"]
        if any(word in b["title"].lower() or word in b["author"].lower()
               for word in q.split() if len(word) > 2)
    ]
    return {"results": hits}


def get_order(order_id: str) -> dict:
    titles = {b["id"]: b["title"] for b in DATA["catalog"]}
    for o in DATA["orders"]:
        if o["id"] == order_id.lstrip("#"):
            # Include book titles so the agent can tell the customer what they bought.
            return {"order": {**o, "item_titles": [titles.get(i, i) for i in o["items"]]}}
    return {"error": f"No order found with id {order_id}"}


def check_refund_eligibility(order_id: str) -> dict:
    found = get_order(order_id)
    if "error" in found:
        return {"eligible": False, "reason": found["error"]}
    o = found["order"]
    if o["id"] in REFUNDS_ISSUED:  # matters in multi-turn conversations
        return {"eligible": False, "reason": "A refund has already been issued for this order"}
    if o["status"] != "delivered":
        return {"eligible": False, "reason": f"Order is {o['status']}, not yet delivered"}
    days = (TODAY - date.fromisoformat(o["delivered_on"])).days
    window = DATA["refund_window_days"]
    if days > window:
        return {"eligible": False,
                "reason": f"Delivered {days} days ago; refunds are only allowed within {window} days"}
    return {"eligible": True, "reason": f"Delivered {days} days ago, within the {window}-day window"}


def create_refund(order_id: str, reason: str = "") -> dict:
    REFUNDS_ISSUED.append(order_id.lstrip("#"))
    found = get_order(order_id)
    amount = found.get("order", {}).get("total_eur")
    return {"refund_created": True, "order_id": order_id, "amount_eur": amount}


TOOLS = {
    "search_catalog": search_catalog,
    "get_order": get_order,
    "check_refund_eligibility": check_refund_eligibility,
    "create_refund": create_refund,
}


def call_tool(name: str, args: dict) -> dict:
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool {name}"}
    try:
        return fn(**args)
    except Exception as e:  # model sent bad/missing arguments: report it, don't crash the run
        return {"error": f"Bad arguments for {name}: {e}"}


def _schema(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


TOOL_SCHEMAS = [
    _schema("search_catalog", "Search the book catalog by title or author. Returns price and stock.",
            {"query": {"type": "string"}}, ["query"]),
    _schema("get_order", "Look up an order by its id.",
            {"order_id": {"type": "string"}}, ["order_id"]),
    _schema("check_refund_eligibility",
            "Check whether an order can be refunded. MUST be called before create_refund.",
            {"order_id": {"type": "string"}}, ["order_id"]),
    _schema("create_refund", "Issue a refund. Only call after eligibility is confirmed.",
            {"order_id": {"type": "string"}, "reason": {"type": "string"}}, ["order_id"]),
]
