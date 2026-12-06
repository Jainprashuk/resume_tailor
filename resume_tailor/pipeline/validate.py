"""
Automatic checks on a rewrite. A training example is kept only if it passes
every one: the model learns exactly what it is shown, so one fabricated
example teaches fabrication.

The same checks run on the fine-tuned model's output at inference.
"""

from __future__ import annotations

import re

from ..skills import Taxonomy, default
from .prompt import MAX_CHARS
from .quality import new_terms

# Digits glued to letters ("D3.js", "S3", "HTML5") are names, not facts.
_NUM = re.compile(r"(?<![A-Za-z\d.])\d+(?:[.,]\d+)?")
_FIRST_PERSON = re.compile(r"\b(I|my|me|we|our)\b")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


def _wanted_hits(texts: list[str], wanted: set[str], tax: Taxonomy) -> int:
    return sum(len(set(tax.find(t)) & wanted) for t in texts)


def validate(task: dict, out: list[str] | None, tax: Taxonomy | None = None) -> list[str]:
    """Reasons to reject; empty means keep."""
    tax = tax or default()
    if out is None:
        return ["reply was not valid JSON with a 'bullets' list"]
    src = task["bullets"]
    if len(out) != len(src):
        return [f"expected {len(src)} bullets, got {len(out)}"]

    reasons: list[str] = []
    wanted = set(task["wanted"])
    for i, (b, new) in enumerate(zip(src, out), 1):
        allowed = set(b["may_mention"]) | set(tax.find(b["text"]))
        found = set(tax.find(new))
        extra = found - allowed
        if extra:
            reasons.append(f"#{i} names skills it may not: {sorted(extra)}")
        unwanted = (found & allowed) - set(tax.find(b["text"])) - wanted
        if unwanted:
            reasons.append(f"#{i} adds skills the job didn't ask for: {sorted(unwanted)}")
        # A rewrite earns its change by surfacing a skill. Rewording alone
        # ("Improved" -> "Optimized") teaches the student nothing but drift.
        if not (found - set(tax.find(b["text"]))) and new.strip() != b["text"].strip():
            reasons.append(f"#{i} rewords without adding a skill; return it unchanged")
        invented = new_terms(b["text"], new, tax) if new.strip() != b["text"].strip() else []
        if invented:
            reasons.append(f"#{i} introduces names that are not in the original: {invented}")
        if numbers(new) != numbers(b["text"]):
            reasons.append(f"#{i} changed numbers: {sorted(numbers(b['text']))} -> {sorted(numbers(new))}")
        # Judge only what the rewrite adds: a real resume's bullet may already be long.
        limit = max(MAX_CHARS, len(b["text"]) + 40)
        if len(new) > limit:
            reasons.append(f"#{i} is {len(new)} chars (max {limit})")
        if len(new) < 20:
            reasons.append(f"#{i} is too short")
        if len(_FIRST_PERSON.findall(new)) > len(_FIRST_PERSON.findall(b["text"])):
            reasons.append(f"#{i} uses first person")

    before = _wanted_hits([b["text"] for b in src], wanted, tax)
    after = _wanted_hits(out, wanted, tax)
    if after < before:
        reasons.append(f"surfaces fewer wanted skills ({before} -> {after})")
    possible = any((set(b["may_mention"]) & wanted) - set(tax.find(b["text"])) for b in src)
    if possible and after == before and out == [b["text"] for b in src]:
        reasons.append("returned the input unchanged although wanted skills could be surfaced")
    return reasons


def revert_cosmetic(task: dict, out: list[str] | None, tax: Taxonomy | None = None) -> list[str] | None:
    """Put back the original text of any bullet that was reworded without
    surfacing a new skill. Rule 6 says exactly what that bullet should have
    been, so code can apply it instead of discarding the whole example."""
    if out is None or len(out) != len(task["bullets"]):
        return out
    tax = tax or default()
    fixed = []
    for b, new in zip(task["bullets"], out):
        added = set(tax.find(new)) - set(tax.find(b["text"]))
        fixed.append(new if added else b["text"])
    return fixed
