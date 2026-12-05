"""
ATS match score: how well the *printed* resume covers a job.

Only printed text counts, because that is all an ATS reads: bullet tags and
unused variants are invisible to it. Scoring a resume before and after
tailoring therefore measures exactly what tailoring changed.

  score = 100 * (0.85 * weighted keyword coverage + 0.15 * title alignment)

Format checks are reported as warnings and never move the score: they are
advice, and folding them in would make the number hard to read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .jd import JobProfile, analyze
from .schema import Job, Resume
from .skills import Taxonomy, default

W_COVERAGE, W_TITLE = 0.85, 0.15
LONG_BULLET = 220      # chars; about two printed lines
LONG_RESUME = 900      # words; past a page for most layouts

_TITLE_NOISE = {
    "senior", "sr", "junior", "jr", "lead", "staff", "principal", "associate",
    "i", "ii", "iii", "iv", "engineer", "developer", "sde", "software", "and",
    "&", "-", "/", "of", "the", "at", "for", "intern", "trainee",
}
_TITLE_SYNONYMS = [
    (re.compile(r"front[- ]end", re.I), "frontend"),
    (re.compile(r"back[- ]end", re.I), "backend"),
    (re.compile(r"full[- ]stack", re.I), "fullstack"),
]


@dataclass
class Missing:
    skill: str
    weight: float
    preferred: bool


@dataclass
class ScoreReport:
    score: int
    coverage: float
    title_match: float
    role: str
    matched: list[str] = field(default_factory=list)
    missing: list[Missing] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def printed_text(r: Resume) -> str:
    """Everything a reader (or ATS) would see, assuming the first variant of each."""
    parts = [r.basics.name]
    if r.headlines:
        parts.append(r.headlines[0].text)
    if r.summaries:
        parts.append(r.summaries[0].text)
    for e in r.experience:
        parts += [e.title, e.company, *(b.text for b in e.bullets)]
    for p in r.projects:
        parts += [p.name, *(b.text for b in p.bullets)]
    for g in r.skills:
        parts += [g.name, ", ".join(g.items)]
    for ed in r.education:
        parts += [ed.degree, ed.school, ed.details]
    parts += r.certifications
    return "\n".join(x for x in parts if x)


def _title_tokens(title: str) -> set[str]:
    t = title.lower()
    for pat, rep in _TITLE_SYNONYMS:
        t = pat.sub(rep, t)
    return {w for w in re.split(r"[^a-z0-9+#.]+", t) if w and w not in _TITLE_NOISE}


def title_alignment(r: Resume, job: Job) -> float:
    want = _title_tokens(job.title)
    if not want:
        return 1.0
    have: set[str] = set()
    for t in [*(h.text for h in r.headlines[:1]), *(e.title for e in r.experience)]:
        have |= _title_tokens(t)
    return len(want & have) / len(want)


def format_warnings(r: Resume) -> list[str]:
    w: list[str] = []
    if not r.basics.email:
        w.append("No email in contact details.")
    if not r.basics.phone:
        w.append("No phone number in contact details.")
    if not r.experience:
        w.append("No Experience section.")
    if not r.skills:
        w.append("No Skills section: ATS keyword matching leans on it heavily.")
    if not r.education:
        w.append("No Education section.")
    bullets = [b.text for e in r.experience for b in e.bullets]
    long = [b for b in bullets if len(b) > LONG_BULLET]
    if long:
        w.append(f"{len(long)} bullet(s) run past ~2 lines; recruiters skim.")
    unquantified = [b for b in bullets if not re.search(r"\d", b)]
    if bullets and len(unquantified) / len(bullets) > 0.5:
        w.append(f"{len(unquantified)} of {len(bullets)} experience bullets have no number; quantify impact where true.")
    words = len(printed_text(r).split())
    if words > LONG_RESUME:
        w.append(f"About {words} words; likely more than one page.")
    return w


def score(r: Resume, job: Job, tax: Taxonomy | None = None,
          profile: JobProfile | None = None) -> ScoreReport:
    tax = tax or default()
    profile = profile or analyze(job, tax)
    present = set(tax.find(printed_text(r)))

    total = sum(profile.skills.values())
    got = sum(w for s, w in profile.skills.items() if s in present)
    coverage = got / total if total else 1.0
    title = title_alignment(r, job)

    return ScoreReport(
        score=round(100 * (W_COVERAGE * coverage + W_TITLE * title)),
        coverage=round(coverage, 3),
        title_match=round(title, 3),
        role=profile.role,
        matched=[s for s in profile.skills if s in present],
        missing=[Missing(s, w, s in profile.preferred)
                 for s, w in profile.skills.items() if s not in present],
        warnings=format_warnings(r),
    )
