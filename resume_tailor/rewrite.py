"""
Tier 1: the fine-tuned model rewrites bullets, after Tier 0 has picked and
ordered them.

Every bullet the model writes must pass the same `validate()` the training
data passed (allowed skills only, numbers unchanged, no invented names, ...).
A bullet that fails goes back to its Tier 0 wording; the resume as a whole
then has to pass `guard.check(allow_rephrase=True)`. If the model is not
reachable, the Tier 0 resume comes back unchanged with `error` set, so
tailoring never fails because of the model.

The summary is rewritten separately by a general model (RT_SUMMARY_MODEL,
default qwen3:8b): the fine-tuned model only learned bullets and pads summaries
with an extra sentence. It passes the same checks plus stricter ones for prose
(no lost details, no growth), with one retry that shows the model its mistakes.

Runs on Ollama: `ollama create resume-tailor -f Modelfile` (see notebooks/).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .guard import check
from .jd import analyze
from .pipeline.prompt import SYSTEM, build_task, parse_reply, user_message
from .pipeline.quality import CONCEPTS, naturalize
from .pipeline.validate import content_words, revert_cosmetic, validate
from .schema import Bullet, Job, Resume, Variant
from .skills import Taxonomy, default

DEFAULT_MODEL = os.environ.get("RT_MODEL", "resume-tailor")
DEFAULT_URL = os.environ.get("RT_OLLAMA_URL", "http://localhost:11434")
SUMMARY_MODEL = os.environ.get("RT_SUMMARY_MODEL", "qwen3:8b")

Generate = Callable[[str, str], str]  # (system, user) -> raw reply


@dataclass
class BulletOutcome:
    before: str           # the Tier 0 text
    after: str            # what is printed
    status: str           # "rewritten" | "kept" (nothing to surface / model left it) | "rejected"
    reasons: list[str] = field(default_factory=list)
    attempt: str | None = None   # what the model wrote, when it was rejected


@dataclass
class RewriteResult:
    resume: Resume
    model: str
    outcomes: dict[tuple[str, int], BulletOutcome]   # (entry name, bullet index) -> outcome
    calls: int = 0
    seconds: float = 0.0
    error: str | None = None
    summary: BulletOutcome | None = None    # None when the resume has no summary or it wasn't attempted

    @property
    def rewritten(self) -> int:
        return sum(o.status == "rewritten" for o in self.outcomes.values())

    @property
    def rejected(self) -> int:
        return sum(o.status == "rejected" for o in self.outcomes.values())


def ollama_generate(model: str = DEFAULT_MODEL, url: str = DEFAULT_URL, think: bool | None = None) -> Generate:
    from .pipeline.teacher import OllamaTeacher
    m = OllamaTeacher(url, model, temperature=0, timeout=180, retries=1, think=think)
    return lambda system, user: m.complete(system, user)


def model_available(model: str = DEFAULT_MODEL, url: str = DEFAULT_URL) -> tuple[bool, str]:
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as r:
            names = {m["name"] for m in json.load(r).get("models", [])}
    except Exception as e:  # noqa: BLE001 -- any failure means "not available"
        return False, f"Ollama is not reachable at {url} ({e.__class__.__name__})."
    if model in names or f"{model}:latest" in names:
        return True, f"{model} via Ollama"
    return False, f"Model {model!r} is not in Ollama. Run: ollama create {model} -f Modelfile"


def _bullet_reasons(reasons: list[str], i: int) -> list[str]:
    return [r for r in reasons if r.startswith(f"#{i + 1} ")]


def _rewrite_entry(task: dict, reply: str, tax: Taxonomy) -> tuple[list[str], list[list[str]], list[str | None]]:
    """Final texts and per-bullet rejection reasons. Bullets that break a rule
    go back to their input text; if the rest still fails, all of them do."""
    src = [b["text"] for b in task["bullets"]]
    out = revert_cosmetic(task, parse_reply(reply), tax)
    reasons = validate(task, out, tax)
    if out is None or len(out) != len(src):
        return src, [reasons] * len(src), [None] * len(src)
    per = [_bullet_reasons(reasons, i) for i in range(len(src))]
    salvaged = [s if per[i] else o for i, (s, o) in enumerate(zip(src, out))]
    # "Unchanged although it could improve" is a training-data rule; at
    # inference, leaving a bullet alone is always safe.
    remaining = [x for x in validate(task, salvaged, tax) if "returned the input unchanged" not in x]
    if remaining:
        return src, [p or [remaining[0]] for p in per], list(out)
    return salvaged, per, list(out)


SUMMARY_SYSTEM = """You add a job's wanted skills to the summary at the top of a resume. You never rewrite it: you only insert short pieces.

Insert into a list of technologies the summary already has: "after" is a technology name copied EXACTLY from the summary, and "text" is a separator plus skill names, such as ", TypeScript" or ", TypeScript, Redux".

Rules:
1. Insert only skills from "can_add". Skip any that would not fit.
2. "text" holds only a separator (", " or " + ") and skill names. No other words.
3. Never insert into a phrase about education or a degree.
4. At most 2 insertions. If no list fits, return no insertions.

Reply with JSON only: {"insert": [{"after": "...", "text": "..."}]}"""


def _experience_skills(r: Resume, tax: Taxonomy) -> set[str]:
    """Skills your jobs back: named in an experience bullet or tagged on one.
    A summary's stack reads as years of work ("2 years, React + Django"), so a
    skill used only in a side project or listed under Skills doesn't qualify."""
    out: set[str] = set()
    for b in (b for e in r.experience for b in e.bullets):
        out |= set(tax.find(" ".join(b.candidates())))
        out |= {c for t in b.tags if (c := tax.canonical(t))}
    return out


def summary_task(original: Resume, text: str, job: Job, tax: Taxonomy) -> dict:
    wanted = list(analyze(job, tax).skills)[:12]
    may = sorted(set(tax.find(text)) | (_experience_skills(original, tax) & set(wanted)))
    return {"job_title": job.title, "wanted": wanted, "bullets": [{"text": text, "may_mention": may}]}


_EDUCATION = re.compile(r"\b(degree|university|college|b\.?tech|bachelor|master'?s|graduat\w*|cgpa|gpa|coursework)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text.strip()) if x]


def validate_summary(task: dict, new: str | None, tax: Taxonomy) -> list[str]:
    """validate()'s rules, plus stricter ones for a paragraph: almost no lost
    details (a summary has room for everything) and no padding."""
    orig = task["bullets"][0]["text"]
    if new is None:
        return ["reply was not valid JSON with a 'summary'"]
    reasons = [r.replace("#1 ", "") for r in validate(task, [new], tax)
               if not any(k in r for k in ("returned the input unchanged", "drops details", "chars (max"))]
    if new.strip() == orig.strip():
        return reasons
    # Sentence by sentence: a skill stays in the sentence that names it, so
    # "from the Django API" can't become "from the Node.js API".
    so, sn = _sentences(orig), _sentences(new)
    if len(so) != len(sn):
        reasons.append(f"has {len(sn)} sentences, the original has {len(so)}: keep the same sentences")
    else:
        for i, (a, b) in enumerate(zip(so, sn), 1):
            gone = sorted(set(tax.find(a)) - set(tax.find(b)))
            if gone:
                reasons.append(f"sentence {i} no longer names {gone}: keep every skill in the sentence it was in")
            added = sorted(set(tax.find(b)) - set(tax.find(a)))
            if added and _EDUCATION.search(a):
                reasons.append(f"sentence {i} is about education; {added} were not learned there: "
                               "put them in a sentence about work, or leave them out")
    acr = lambda t: set(re.findall(r"\b[A-Z][A-Z0-9]{1,5}\b", t))      # DSA, OOP, CS, NBFC, B2B
    if acr(orig) - acr(new):
        reasons.append(f"drops details from the original: {sorted(acr(orig) - acr(new))}")
    lost = content_words(orig) - content_words(new)
    if len(lost) > 2:
        reasons.append(f"drops details from the original: {sorted(lost)[:8]}")
    reasons = [r + ". Titles stay word for word as in the original" if r.startswith("introduces names") else r
               for r in reasons]
    if len(new) > len(orig) * 1.12 + 20:
        reasons.append(f"is {len(new)} chars, the original is {len(orig)}: keep it about the same length")
    return reasons


def _parse_insertions(reply: str) -> list[dict] | None:
    start, end = reply.find("{"), reply.rfind("}")
    try:
        items = json.loads(reply[start:end + 1]).get("insert") if 0 <= start < end else None
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(items, list):
        return None
    return [i for i in items if isinstance(i, dict) and isinstance(i.get("after"), str)
            and isinstance(i.get("text"), str) and i["after"] and i["text"].strip()]


def apply_insertions(text: str, items: list[dict]) -> str:
    """Insert each piece after the first occurrence of its anchor phrase.
    Every original character stays, in order."""
    out = text
    for it in items:
        k = out.find(it["after"])
        if k >= 0:
            k += len(it["after"])
            out = out[:k] + it["text"].rstrip() + out[k:]
    return out


_SEP = r"(?:,\s*|\s*\+\s*|\s*/\s*|,?\s+and\s+)"
_LIST = re.compile(rf"{_SEP}S(?:{_SEP}S)*")


def _insertion_reasons(text: str, it: dict, task: dict, tax: Taxonomy) -> list[str]:
    k = text.find(it["after"])
    if k < 0:
        return [f"anchor {it['after'][:40]!r} is not in the summary: copy the phrase exactly"]
    end = k + len(it["after"])
    if not any(e == end for _, e, _ in tax.spans(text)):
        return [f"anchor {it['after'][:40]!r} does not end with a technology name: insert into a list of technologies"]
    if re.match(r"[/\w.\-]", text[end:end + 1]):
        return [f"anchor {it['after'][:40]!r} is part of a longer name ({it['after']}{text[end:end + 8]}…): "
                "insert after the whole name"]
    ins = it["text"].rstrip()
    shape = ins
    for s0, e0, _ in reversed(tax.spans(ins)):
        shape = shape[:s0] + "S" + shape[e0:]
    if not _LIST.fullmatch(shape):
        return [f"insertion {ins[:40]!r} must be a separator plus skill names only, like ', TypeScript'"]
    concepts = sorted(set(tax.find(ins)) & CONCEPTS)
    if concepts:
        return [f"insertion names practices {concepts}: insert tools and languages only"]
    already = set(tax.find(ins)) & set(tax.find(text))
    if already:
        return [f"insertion repeats {sorted(already)}, already in the summary"]
    return validate_summary(task, naturalize(text, apply_insertions(text, [it]), tax), tax)


def rewrite_summary(original: Resume, text: str, job: Job, generate: Generate, tax: Taxonomy,
                    retries: int = 1) -> tuple[BulletOutcome, int]:
    """(outcome, model calls). The model proposes insertions; each one is
    checked on its own and only the ones that pass are applied, so nothing
    the user wrote can be lost or changed. Falls back to `text`."""
    task = summary_task(original, text, job, tax)
    wanted, may = set(task["wanted"]), set(task["bullets"][0]["may_mention"])
    if not (may & wanted) - set(tax.find(text)):      # nothing the summary could add
        return BulletOutcome(text, text, "kept"), 0
    # Practices ("web performance") read wrong in a stack list; they belong in bullets.
    can_add = [w for w in task["wanted"] if w in may and w not in tax.find(text) and w not in CONCEPTS]
    if not can_add:
        return BulletOutcome(text, text, "kept"), 0
    msg = json.dumps({"job_title": job.title, "summary": text, "can_add": can_add}, ensure_ascii=False)
    user, calls, kept, reasons, attempt = msg, 0, [], [], None
    for _ in range(1 + retries):
        reply = generate(SUMMARY_SYSTEM, user)
        calls += 1
        items = _parse_insertions(reply)
        if items is None:
            reasons = ["reply was not valid JSON with an 'insert' list"]
        else:
            per = [(it, _insertion_reasons(text, it, task, tax)) for it in items[:2]]
            kept = [it for it, r in per if not r]
            reasons = [x for _, r in per for x in r]
            attempt = apply_insertions(text, items[:2]) if items else None
            if kept:
                new = naturalize(text, apply_insertions(text, kept), tax)
                together = validate_summary(task, new, tax)
                if not together:
                    return BulletOutcome(text, new, "rewritten"), calls
                reasons, kept = together, []
            elif not items:
                return BulletOutcome(text, text, "kept"), calls
        user = (f"{msg}\n\nYour previous answer:\n{reply.strip()}\n\nIt broke these rules:\n"
                + "\n".join(f"- {r}" for r in reasons) + "\n\nFix only those problems. Reply with JSON only.")
    return BulletOutcome(text, text, "rejected", reasons, attempt), calls


def rewrite(original: Resume, tailored: Resume, job: Job, *, tax: Taxonomy | None = None,
            generate: Generate | None = None, model: str = DEFAULT_MODEL,
            summary_generate: Generate | None = None) -> RewriteResult:
    tax = tax or default()
    generate = generate or ollama_generate(model)
    profile = analyze(job, tax)
    wanted = set(list(profile.skills)[:12])
    r = tailored.model_copy(deep=True)
    res = RewriteResult(resume=r, model=model, outcomes={})
    t0 = time.monotonic()

    entries = [(e.company, e) for e in r.experience] + [(p.name, p) for p in r.projects]
    for name, entry in entries:
        if not entry.bullets:
            continue
        task = build_task(job.title, profile, entry.bullets, tax)
        # Skip the call when no bullet could surface a wanted skill.
        if not any((set(b["may_mention"]) & wanted) - set(tax.find(b["text"])) for b in task["bullets"]):
            for i, b in enumerate(entry.bullets):
                res.outcomes[(name, i)] = BulletOutcome(b.text, b.text, "kept")
            continue
        try:
            reply = generate(SYSTEM, user_message(task))
            res.calls += 1
        except Exception as e:  # noqa: BLE001 -- the model is optional; Tier 0 stands
            res.error = f"Model call failed: {e}"
            res.resume = tailored
            res.outcomes = {}
            break
        texts, per, attempts = _rewrite_entry(task, reply, tax)
        new_bullets = []
        for i, (b, text) in enumerate(zip(entry.bullets, texts)):
            status = "rejected" if per[i] and text == b.text else ("rewritten" if text != b.text else "kept")
            rejected = status == "rejected"
            res.outcomes[(name, i)] = BulletOutcome(b.text, text, status, per[i] if rejected else [],
                                                    attempts[i] if rejected and attempts[i] != b.text else None)
            new_bullets.append(Bullet(text=text, tags=b.tags) if text != b.text else b)
        entry.bullets = new_bullets

    if r.summaries and not res.error:
        try:
            gen = summary_generate or ollama_generate(SUMMARY_MODEL, think=False)
            out, n = rewrite_summary(original, r.summaries[0].text, job, gen, tax)
            res.calls += n
            res.summary = out
            if out.status == "rewritten":
                r.summaries = [Variant(text=out.after, roles=r.summaries[0].roles)]
        except Exception as e:  # noqa: BLE001 -- the summary model is optional too
            res.summary = BulletOutcome(r.summaries[0].text, r.summaries[0].text, "rejected",
                                        [f"Summary model call failed: {e}"])

    violations = check(original, res.resume, tax=tax, allow_rephrase=True)
    if violations:
        res.error = "Guard rejected the model's resume: " + "; ".join(violations[:3])
        res.resume = tailored
        res.outcomes = {k: BulletOutcome(o.before, o.before, "rejected", ["guard"], o.after) if o.status == "rewritten" else o
                        for k, o in res.outcomes.items()}
        if res.summary and res.summary.status == "rewritten":
            res.summary = BulletOutcome(res.summary.before, res.summary.before, "rejected", ["guard"], res.summary.after)
    res.seconds = round(time.monotonic() - t0, 1)
    return res
