"""
Data-quality checks beyond `validate`, found by reading real teacher output:

- clean_title: LinkedIn posts rarely open with a job title. Pull the role out
  ("We're Hiring: Senior Front-End Developer | Gurgaon" -> "Senior Front-End
  Developer"), or return None when the post names no role at all (someone
  showing off a project, a list of openings, a hook line).
- new_terms: capitalised names or acronyms a rewrite introduced that are in
  neither the original nor the skill list ("AWS IAM" from "access controls").
  The taxonomy can't flag a term it doesn't know; this catches most of them.
- backwards_claim: seeds that say a bad metric went up or a good one went
  down ("increasing load time by 30%"). The student would copy them.
"""

from __future__ import annotations

import re
import unicodedata

from ..skills import Taxonomy, default

_ROLE = (r"engineers?|engineering|developers?|devs?|sdes?|sdets?|programmers?|architects?|scientists?|analysts?|"
         r"interns?|dbas?|administrators?|leads?|testers?|experts?|specialists?|consultants?")
_ROLE_RE = re.compile(rf"\b(?:{_ROLE})\b", re.I)
_TAIL = re.compile(rf"^(.*\b(?:{_ROLE})\b(?:\s+(?:intern|lead|ii|iii|iv|i))?)", re.I)
_HIRING = re.compile(r"^.*?\b(?:hiring|recruiting|job title|position|role|opening|recrutar|requirement|"
                     r"looking for|seeking|wanted)\b"
                     r"(?:\s+(?:alert|now|for|a|an|the|experienced|skilled|talented|passionate)\b)*"
                     r"\s*[:!|–—\-]*\s*", re.I)
_FIRST_PERSON = re.compile(r"\b(?:my|me|i’ve|i've)\b|\bi[’']m\b(?!\s+hiring)|\bI\s+(?:built|am|have|was|just|recently|made)\b", re.I)
_SPLIT = re.compile(r"\s*(?:\||!|—|–|\s-\s|\(|\)|\.\s|\[|\]|\bat\b|@|\bin\b)\s*", re.I)
_SMALL = {"and", "or", "of", "for", "the", "a", "an", "to", "with", "&", "/"}


def _case(phrase: str, tax: Taxonomy) -> str:
    if not phrase.isupper():
        return phrase
    out = []
    for w in phrase.split():
        canon = tax.canonical(w.strip(",&/"))
        if canon and canon.lower() == w.strip(",&/").lower():
            out.append(w.replace(w.strip(",&/"), canon))
        elif len(w) <= 3 and w.isalpha() and w.lower() not in _SMALL:
            out.append(w)                                   # SRE, SDE, AI, II
        else:
            out.append(w.lower() if w.lower() in _SMALL else w.capitalize())
    return " ".join(out)


def clean_title(title: str, tax: Taxonomy | None = None) -> str | None:
    tax = tax or default()
    t = unicodedata.normalize("NFKC", title or "")
    t = re.sub(r"^\[[^\]]*\]\s*[^:]*:\s*", "", t)            # pasted WhatsApp prefix
    t = "".join(c for c in t if unicodedata.category(c)[0] in "LNPZ" or c in "+#&/|")
    t = t.replace("#", " ").replace("*", " ")
    if _FIRST_PERSON.search(t):
        return None
    if re.search(r"\baspiring\b|\bopen to work\b", t, re.I):   # a person's headline, not a job
        return None
    while _HIRING.match(t) and _ROLE_RE.search(_HIRING.sub("", t, count=1)) and _HIRING.sub("", t, count=1) != t:
        t = _HIRING.sub("", t, count=1)
    t = t.strip(" \"'“”‘’")
    for seg in _SPLIT.split(t):
        seg = re.sub(r"^[\s\d.:)\-–+]+(?:yrs?|years?)?\b", "", seg, flags=re.I).strip(" ,:;-")
        m = _TAIL.match(seg)
        if not m:
            continue
        role = m.group(1).strip(" ,")
        if len(role.split()) > 9:
            continue
        return _case(role, tax)
    return None


_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-/]*[A-Za-z0-9+#]|[A-Z]")


def new_terms(original: str, new: str, tax: Taxonomy | None = None) -> list[str]:
    """Capitalised words / acronyms in `new` that are not in `original` and are
    not part of a recognised skill name. The first word (the verb) is skipped."""
    tax = tax or default()
    covered = [(s, e) for s, e, _ in tax.spans(new)]
    low = original.lower()
    flat = re.sub(r"[\s\-]", "", low)
    out = []
    for i, m in enumerate(_WORD.finditer(new)):
        if i == 0:
            continue
        # "Python/Django" is two names: judge each part on its own.
        pos = m.start()
        for w in m.group(0).split("/"):
            start, pos = pos, pos + len(w) + 1
            if not w or not (w[0].isupper() or sum(c.isupper() for c in w) >= 2):
                continue
            if any(s <= start and start + len(w) <= e for s, e in covered) or tax.find(w):
                continue
            if re.search(rf"(?<![a-z]){re.escape(w.lower())}(?![a-z])", low):
                continue
            if w.lower().replace("-", "") in flat:                # "Realtime" vs "real-time"
                continue
            if "-" in w and tax.find(w.split("-")[0]):            # "Redux-based"
                continue
            out.append(w)
    return out


# Skills that are ideas, not product names: ordinary words, lowercase mid-sentence
# ("improved web performance"). The model tends to paste them as Title-Case labels.
CONCEPTS = {"Micro-frontends", "Design Systems", "Accessibility", "Responsive Design", "Web Performance",
            "Microservices", "Machine Learning", "Unit Testing", "System Design"}


def naturalize(original: str, new: str, tax: Taxonomy | None = None) -> str:
    """Lowercase concept skills the rewrite added in Title Case mid-sentence
    ("optimized for Web Performance" -> "optimized for web performance").
    Mentions already in the original keep the writer's own casing."""
    tax = tax or default()
    out = new
    for s, e, name in reversed(tax.spans(new)):
        text = new[s:e]
        if name not in CONCEPTS or text == text.lower() or text in original:
            continue
        if s == 0 or re.search(r"[.!?:]\s*$", new[:s]):        # starts a sentence
            continue
        out = out[:s] + text.lower() + out[e:]
    return out


_BAD_UP = re.compile(
    r"\b(?:increas|boost|rais|doubl|tripl|grow|grew)\w*\s+(?:\w+\s+){0,3}?"
    r"(?:load(?:ing)? times?|latency|response times?|downtime|errors?|bugs?|costs?|churn|crash(?:es)?|"
    r"failures?|incidents?|build times?|bounce rates?|wait times?|time to \w+)\b"
    r"(?!\s+(?:detection|resolution|response|handling|visibility|savings?|reduction|coverage))", re.I)
_BAD_DOWN = re.compile(
    r"\b(?:reduc|decreas|lower|cut|drop)\w*\s+(?:\w+\s+){0,2}?"
    r"(?:throughput|uptime|conversions?|engagement|retention|satisfaction|reliability|availability|"
    r"accuracy|test coverage|revenue)\b(?!\s+(?:gaps?|loss|issues?|drops?|risks?))", re.I)


def backwards_claim(text: str) -> bool:
    return bool(_BAD_UP.search(text) or _BAD_DOWN.search(text))
