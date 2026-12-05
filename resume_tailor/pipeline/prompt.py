"""
The rewrite task: one prompt format, shared by data generation, training and
inference. If these strings change, regenerate the dataset and retrain -- a
model fine-tuned on one format degrades quietly on another.

Unit of work: one experience (or project) entry against one job. Small inputs
and outputs keep CPU inference fast and make each output easy to verify.
"""

from __future__ import annotations

import json

from ..jd import JobProfile
from ..schema import Bullet
from ..skills import Taxonomy

MAX_WANTED = 12
MAX_CHARS = 220

SYSTEM = f"""You rewrite resume bullets so they match a job, without inventing anything.

Rules:
1. Return exactly one rewritten bullet per input bullet, in the same order.
2. A bullet may name only skills from its own "may_mention" list. Never name any other technology, tool or skill.
3. Only add a skill that is in BOTH the bullet's "may_mention" and "wanted", and only where it fits what the bullet describes. Skills already in the bullet's text may stay.
4. Keep every fact and every number exactly as given. Add no new numbers, scope, team size or outcomes.
5. One sentence, starting with a past-tense action verb, at most {MAX_CHARS} characters. No "I" or "my".
6. If a bullet has nothing relevant to surface, return it unchanged.

Reply with JSON only: {{"bullets": ["...", "..."]}}"""


def may_mention(b: Bullet, tax: Taxonomy) -> list[str]:
    """Skills a bullet is allowed to name: those its text names plus its tags."""
    out = list(tax.find(b.text))
    for t in b.tags:
        c = tax.canonical(t)
        if c and c not in out:
            out.append(c)
    return out


def build_task(job_title: str, profile: JobProfile, bullets: list[Bullet],
               tax: Taxonomy) -> dict:
    return {
        "job_title": job_title,
        "role": profile.role,
        "wanted": list(profile.skills)[:MAX_WANTED],  # already sorted by weight
        "bullets": [{"text": b.text, "may_mention": may_mention(b, tax)} for b in bullets],
    }


def user_message(task: dict) -> str:
    """What the student sees, in training and at inference."""
    return json.dumps({
        "job_title": task["job_title"],
        "wanted": task["wanted"],
        "bullets": [{"text": b["text"], "may_mention": b["may_mention"]} for b in task["bullets"]],
    }, ensure_ascii=False)


# The teacher also gets each bullet's "full" sentence (where its technologies
# were really used), when the seed has one. It is never part of a training
# example: the student must learn to place skills without it.
TEACHER_SYSTEM = SYSTEM + """

Some bullets include "reference": the original sentence showing where each technology was really used. Use it to place skills naturally, but still add only skills that are in "wanted", and keep the bullet's facts and numbers."""


def teacher_message(task: dict) -> str:
    return json.dumps({
        "job_title": task["job_title"],
        "wanted": task["wanted"],
        "bullets": [{"text": b["text"], "may_mention": b["may_mention"],
                     **({"reference": b["reference"]} if b.get("reference") else {})}
                    for b in task["bullets"]],
    }, ensure_ascii=False)


def assistant_message(bullets: list[str]) -> str:
    return json.dumps({"bullets": bullets}, ensure_ascii=False)


def parse_reply(text: str) -> list[str] | None:
    """The bullets from a model reply, tolerating code fences and chatter."""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    bullets = data.get("bullets") if isinstance(data, dict) else None
    if not isinstance(bullets, list) or not all(isinstance(b, str) for b in bullets):
        return None
    return [b.strip() for b in bullets]
