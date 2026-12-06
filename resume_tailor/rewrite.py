"""
Tier 1: the fine-tuned model rewrites bullets, after Tier 0 has picked and
ordered them.

Every bullet the model writes must pass the same `validate()` the training
data passed (allowed skills only, numbers unchanged, no invented names, ...).
A bullet that fails goes back to its Tier 0 wording; the resume as a whole
then has to pass `guard.check(allow_rephrase=True)`. If the model is not
reachable, the Tier 0 resume comes back unchanged with `error` set, so
tailoring never fails because of the model.

Runs on Ollama: `ollama create resume-tailor -f Modelfile` (see notebooks/).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .guard import check
from .jd import analyze
from .pipeline.prompt import SYSTEM, build_task, parse_reply, user_message
from .pipeline.validate import revert_cosmetic, validate
from .schema import Bullet, Job, Resume
from .skills import Taxonomy, default

DEFAULT_MODEL = os.environ.get("RT_MODEL", "resume-tailor")
DEFAULT_URL = os.environ.get("RT_OLLAMA_URL", "http://localhost:11434")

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

    @property
    def rewritten(self) -> int:
        return sum(o.status == "rewritten" for o in self.outcomes.values())

    @property
    def rejected(self) -> int:
        return sum(o.status == "rejected" for o in self.outcomes.values())


def ollama_generate(model: str = DEFAULT_MODEL, url: str = DEFAULT_URL) -> Generate:
    from .pipeline.teacher import OllamaTeacher
    m = OllamaTeacher(url, model, temperature=0, timeout=120, retries=1, think=None)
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


def rewrite(original: Resume, tailored: Resume, job: Job, *, tax: Taxonomy | None = None,
            generate: Generate | None = None, model: str = DEFAULT_MODEL) -> RewriteResult:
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

    violations = check(original, res.resume, tax=tax, allow_rephrase=True)
    if violations:
        res.error = "Guard rejected the model's resume: " + "; ".join(violations[:3])
        res.resume = tailored
        res.outcomes = {k: BulletOutcome(o.before, o.before, "rejected", ["guard"], o.after) if o.status == "rewritten" else o
                        for k, o in res.outcomes.items()}
    res.seconds = round(time.monotonic() - t0, 1)
    return res
