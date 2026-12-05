"""
Score a model on exported examples with the same rules the dataset was
filtered by. Used by the Kaggle notebook (before vs after fine-tuning) and
anywhere else a model's rewrites need checking.

`generate(messages) -> str` is any function that runs a model on the
system + user messages and returns its raw reply.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from ..skills import Taxonomy, default
from .prompt import parse_reply
from .validate import revert_cosmetic, validate


def task_from_example(ex: dict) -> tuple[list[dict], dict, list[str] | None]:
    """(prompt messages, task, teacher's bullets) from one chat-format example."""
    msgs = ex["messages"]
    user = json.loads(msgs[1]["content"])
    task = {"job_title": user["job_title"], "wanted": user["wanted"], "bullets": user["bullets"]}
    return msgs[:2], task, parse_reply(msgs[2]["content"]) if len(msgs) > 2 else None


def surfaced(task: dict, out: list[str], tax: Taxonomy) -> int:
    """Wanted skills newly named across the bullets."""
    wanted = set(task["wanted"])
    return sum(len((set(tax.find(o)) - set(tax.find(b["text"]))) & wanted)
               for b, o in zip(task["bullets"], out))


def score_reply(task: dict, reply: str, tax: Taxonomy | None = None) -> dict:
    tax = tax or default()
    raw = parse_reply(reply)
    out = revert_cosmetic(task, raw, tax)
    reasons = validate(task, out, tax)
    return {
        "json_ok": raw is not None and len(raw) == len(task["bullets"]),
        "passed": not reasons,
        "reasons": reasons,
        "output": out,
        "surfaced": surfaced(task, out, tax) if out and not reasons else 0,
    }


def evaluate(examples: list[dict], generate: Callable[[list[dict]], str],
             limit: int | None = None, log=print) -> dict:
    tax = default()
    rows = []
    for i, ex in enumerate(examples[:limit] if limit else examples, 1):
        msgs, task, ref = task_from_example(ex)
        r = score_reply(task, generate(msgs), tax)
        r["reference_surfaced"] = surfaced(task, ref, tax) if ref else 0
        r["task"] = task
        r["reference"] = ref
        rows.append(r)
        if i % 10 == 0:
            log(f"  {i} evaluated")
    n = len(rows) or 1
    passed = [r for r in rows if r["passed"]]
    return {
        "n": len(rows),
        "json_ok": round(sum(r["json_ok"] for r in rows) / n, 3),
        "pass_rate": round(len(passed) / n, 3),
        # How much tailoring the clean outputs do, against the teacher's.
        "surfaced_per_example": round(sum(r["surfaced"] for r in rows) / n, 2),
        "teacher_surfaced_per_example": round(sum(r["reference_surfaced"] for r in rows) / n, 2),
        "rows": rows,
    }
