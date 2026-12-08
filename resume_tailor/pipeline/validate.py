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
from .quality import naturalize, new_terms

# Digits glued to letters ("D3.js", "S3", "HTML5") are names, not facts.
_NUM = re.compile(r"(?<![A-Za-z\d.])\d+(?:[.,]\d+)?")
_FIRST_PERSON = re.compile(r"\b(I|my|me|we|our)\b")


_WORD = re.compile(r"[a-z][a-z0-9+#.\-]*")
_STOP = set("""about after also among and around based both build built from have into more most other over such than that
the their them then there these this those through used using with within while where which across along being""".split())
# Action verbs get restructured ("Reduced X by implementing Y" -> "Implemented Y, reducing X"); that's fine.
_VERBS = set("""improv reduc optimiz implement enhanc increas decreas automat configur integrat refactor develop
design creat enabl ensur deliver lead led manag boost streamlin accelerat achiev establish launch migrat
architect engineer employ utiliz leverag drive driv own scal support handl perform work cut ship""".split())


def _stem(w: str) -> str:
    w = w.strip(".-")
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ed", "es", "s", "e"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    """Stems of meaningful words (4+ letters, not filler, not action verbs): the details a rewrite must keep."""
    out = set()
    for w in _WORD.findall(text.lower()):
        st = _stem(w)
        if len(w) >= 4 and w not in _STOP and not any(st.startswith(v) for v in _VERBS):
            out.add(st)
    return out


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
        orig_words = content_words(b["text"])
        if orig_words and new.strip() != b["text"].strip():
            lost = orig_words - content_words(new)
            if len(lost) > max(2, 0.2 * len(orig_words)):
                reasons.append(f"#{i} drops details from the original: {sorted(lost)[:6]}")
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
    been, so code can apply it instead of discarding the whole example.
    Concept skills pasted in as Title-Case labels are lowercased (`naturalize`)."""
    if out is None or len(out) != len(task["bullets"]):
        return out
    tax = tax or default()
    fixed = []
    for b, new in zip(task["bullets"], out):
        added = set(tax.find(new)) - set(tax.find(b["text"]))
        fixed.append(naturalize(b["text"], new, tax) if added else b["text"])
    return fixed
