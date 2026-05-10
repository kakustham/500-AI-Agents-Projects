"""Tool implementations loaded and filtered via agent_config.yaml."""

import ast
import datetime
import json
import math
import operator
import re
import urllib.parse
import urllib.request
from typing import Any


# ---------------------------------------------------------------------------
# Safe calculator
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_SAFE_NAMES = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_NAMES:
        return _SAFE_NAMES[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call):
        func = node.func.id if isinstance(node.func, ast.Name) else None
        if func in _SAFE_NAMES and callable(_SAFE_NAMES[func]):
            args = [_eval_node(a) for a in node.args]
            return _SAFE_NAMES[func](*args)
    raise ValueError(f"Unsafe expression node: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Wikipedia summary
# ---------------------------------------------------------------------------

def wikipedia(topic: str) -> str:
    """Return a short Wikipedia summary for *topic*."""
    encoded = urllib.parse.quote(topic.replace(" ", "_"))
    url = (
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ReactAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return data.get("extract", "No summary found.")
    except Exception as exc:
        return f"Wikipedia lookup failed: {exc}"


# ---------------------------------------------------------------------------
# Web search (DuckDuckGo Instant Answer API — no key required)
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo Instant Answer API."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_redirect=1&no_html=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ReactAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        results: list[str] = []
        if data.get("AbstractText"):
            results.append(data["AbstractText"])
        for item in data.get("RelatedTopics", [])[:max_results]:
            if isinstance(item, dict) and item.get("Text"):
                results.append(item["Text"])
        return "\n".join(results) if results else "No results found."
    except Exception as exc:
        return f"Web search failed: {exc}"


# ---------------------------------------------------------------------------
# Current date/time
# ---------------------------------------------------------------------------

def datetime_now() -> str:
    """Return the current UTC date and time."""
    return datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS: dict[str, Any] = {
    "calculator": calculator,
    "wikipedia": wikipedia,
    "web_search": web_search,
    "datetime": datetime_now,
}
