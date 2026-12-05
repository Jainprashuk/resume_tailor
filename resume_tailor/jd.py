"""
Job description -> JobProfile: which skills it wants, how much, and the role.

Weights reflect where a skill appears:
  in the title            3.0
  in the site's tags      1.5
  a required line         1.0
  a nice-to-have line     0.5   ("bonus", "good to have", "is a plus" ...)
plus 0.25 per extra mention, capped at +1.0. A skill keeps its strongest
placement: one mention under "Requirements" outranks three under "Bonus".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import Job
from .skills import Taxonomy, default

ROLES = ("frontend", "backend", "fullstack", "mobile", "data", "devops")

W_TITLE, W_TAG, W_REQUIRED, W_PREFERRED = 3.0, 1.5, 1.0, 0.5

_PREF = re.compile(
    r"nice[- ]to[- ]have|good[- ]to[- ]have|preferred|bonus|\bplus\b|desirable|added advantage|optional",
    re.I,
)
_REQ_HEAD = re.compile(
    r"requirements?|required|must[- ]haves?|qualifications?|what you('ll)? (need|bring)|"
    r"responsibilit|skills|what you('ll)? do|about the role|tech stack",
    re.I,
)

# Title words that decide the role outright. Checked in order: "full stack"
# must win before its "stack" words are read as backend.
_TITLE_ROLE = [
    ("fullstack", re.compile(r"full[- ]?stack|mern|mean", re.I)),
    ("mobile", re.compile(r"android|\bios\b|mobile|flutter|react native", re.I)),
    ("frontend", re.compile(r"front[- ]?end|\bui\b|react|angular|vue|web developer|javascript", re.I)),
    ("backend", re.compile(r"back[- ]?end|node|java\b|python|golang|django|api", re.I)),
    ("data", re.compile(r"\bdata\b|\bml\b|machine learning|\bai\b|analyst", re.I)),
    ("devops", re.compile(r"devops|\bsre\b|platform|cloud|infrastructure", re.I)),
]

# Which skill categories count toward each role when the title is silent.
_CATEGORY_ROLE = {
    "frontend": "frontend", "design": "frontend",
    "backend": "backend", "database": "backend",
    "mobile": "mobile", "data": "data", "devops": "devops",
}


@dataclass
class JobProfile:
    role: str
    skills: dict[str, float] = field(default_factory=dict)  # canonical -> weight
    preferred: set[str] = field(default_factory=set)        # only ever nice-to-have
    title_skills: set[str] = field(default_factory=set)
    text: str = ""

    def weight(self, skill: str) -> float:
        return self.skills.get(skill, 0.0)


def detect_role(title: str, skills: dict[str, float], tax: Taxonomy) -> str:
    for role, pat in _TITLE_ROLE:
        if pat.search(title or ""):
            return role
    totals: dict[str, float] = {}
    for name, w in skills.items():
        r = _CATEGORY_ROLE.get(tax.category(name))
        if r:
            totals[r] = totals.get(r, 0.0) + w
    if not totals:
        return "fullstack"
    all_w = sum(totals.values())
    fe, be = totals.get("frontend", 0.0), totals.get("backend", 0.0)
    if fe / all_w >= 0.3 and be / all_w >= 0.3:
        return "fullstack"
    return max(totals, key=totals.get)


def analyze(job: Job, tax: Taxonomy | None = None) -> JobProfile:
    tax = tax or default()
    base: dict[str, float] = {}
    mentions: dict[str, int] = {}
    pref_only: dict[str, bool] = {}

    def add(name: str, w: float, n: int = 1, preferred: bool = False) -> None:
        base[name] = max(base.get(name, 0.0), w)
        mentions[name] = mentions.get(name, 0) + n
        pref_only[name] = pref_only.get(name, True) and preferred

    title_skills = set(tax.find(job.title))
    for s in title_skills:
        add(s, W_TITLE)

    for tag in job.tags:
        c = tax.canonical(tag)
        if c:
            add(c, W_TAG)

    section_pref = False
    for line in (job.description or "").splitlines():
        stripped = line.strip(" \t-*•:#").strip()
        if not stripped:
            continue
        found = tax.find(stripped)
        is_heading = len(stripped) <= 60 and not found
        if is_heading and _PREF.search(stripped):
            section_pref = True
            continue
        if is_heading and _REQ_HEAD.search(stripped):
            section_pref = False
            continue
        line_pref = section_pref or bool(_PREF.search(stripped))
        for name, n in found.items():
            add(name, W_PREFERRED if line_pref else W_REQUIRED, n, line_pref)

    skills = {
        name: round(w + min(1.0, 0.25 * max(0, mentions[name] - 1)), 2)
        for name, w in base.items()
    }
    preferred = {n for n, p in pref_only.items() if p and n not in title_skills}
    return JobProfile(
        role=detect_role(job.title, skills, tax),
        skills=dict(sorted(skills.items(), key=lambda kv: -kv[1])),
        preferred=preferred,
        title_skills=title_skills,
        text=f"{job.title}\n{job.description}",
    )
