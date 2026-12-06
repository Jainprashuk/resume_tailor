"""
Tier 0 tailoring: no LLM, no network, milliseconds per job.

It only ever *chooses and orders* what you wrote:
  - picks the headline and summary that suit the job's role
  - picks, per bullet, the variant that names the most wanted skills
  - orders bullets within each role by relevance (roles stay chronological)
  - keeps the most relevant projects
  - orders skills so the wanted ones come first
  - adds to the Skills section a wanted skill you *tagged* on a bullet but
    never listed (you declared it; it was just not printed)

It never writes a sentence or adds a skill you did not declare, and guard.py
checks that. A later tier (a local fine-tuned model) can rephrase on top of
this output behind the same guard.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ats import ScoreReport, printed_text, score
from .embed import Embedder
from .jd import JobProfile, analyze
from .schema import Bullet, Job, Project, Resume, SkillGroup, Variant
from .skills import Taxonomy, default

W_EMBED = 2.0       # an embedding similarity of 1.0 is worth this much skill weight
W_ROLE_MATCH = 5.0  # a summary written for this role beats a generic one


@dataclass
class TailorResult:
    resume: Resume
    role: str
    before: ScoreReport
    after: ScoreReport
    changes: list[str] = field(default_factory=list)


class _Scorer:
    def __init__(self, profile: JobProfile, tax: Taxonomy, embedder: Embedder | None):
        self.p, self.tax, self.emb = profile, tax, embedder

    def text(self, text: str, extra: list[str] = ()) -> float:
        skills = set(self.tax.find(text))
        skills |= {c for t in extra if (c := self.tax.canonical(t))}
        s = sum(self.p.weight(k) for k in skills)
        if self.emb:
            s += W_EMBED * self.emb.similarity(text, self.p.text)
        return s

    def bullet(self, b: Bullet) -> float:
        return self.text(b.text, b.tags)


def _pick_variant(options: list[Variant], role: str, sc: _Scorer) -> Variant | None:
    fitting = [v for v in options if not v.roles or role in v.roles] or options
    if not fitting:
        return None
    # max() keeps the first of equals, so your own ordering breaks ties.
    return max(fitting, key=lambda v: sc.text(v.text) + (W_ROLE_MATCH if role in v.roles else 0))


def _choose_bullet(b: Bullet, sc: _Scorer) -> tuple[Bullet, bool]:
    best = max(b.candidates(), key=lambda t: sc.text(t))
    return Bullet(text=best, tags=b.tags), best != b.text


def _order_skills(groups: list[SkillGroup], profile: JobProfile, tax: Taxonomy) -> list[SkillGroup]:
    def w(item: str) -> float:
        c = tax.canonical(item)
        return profile.weight(c) if c else 0.0

    out = []
    for g in groups:
        items = sorted(g.items, key=lambda i: -w(i))  # sorted() is stable
        out.append(SkillGroup(name=g.name, items=items))
    return sorted(out, key=lambda g: -sum(w(i) for i in g.items))


def _declared_unlisted(r: Resume, printed: set[str], profile: JobProfile,
                       tax: Taxonomy) -> list[str]:
    """Wanted skills you tagged on a bullet or project but that never print."""
    tagged: list[str] = []
    for b in [*(b for e in r.experience for b in e.bullets),
              *(b for p in r.projects for b in p.bullets)]:
        tagged += b.tags
    for p in r.projects:
        tagged += p.tags
    out = []
    for t in tagged:
        c = tax.canonical(t)
        if c and profile.weight(c) and c not in printed and c not in out:
            out.append(c)
    return out


def _home_group(skill: str, groups: list[SkillGroup], tax: Taxonomy) -> int:
    """The group that already holds the most skills of the same category."""
    cat = tax.category(skill)

    def same(g: SkillGroup) -> int:
        return sum(1 for i in g.items if (c := tax.canonical(i)) and tax.category(c) == cat)

    return max(range(len(groups)), key=lambda i: same(groups[i]))


def claim(resume: Resume, skill: str, places: list[tuple[str, int, int]] = (),
          *, tax: Taxonomy | None = None) -> tuple[Resume, str]:
    """You say you have `skill`. Tag it on the bullets where you used it
    (`places`: ("experience"|"project", entry index, bullet index)) -- tailoring
    then lists it under Skills and the model may name it in those bullets.
    With no places it goes straight into the Skills section. Returns the
    updated resume (a copy) and the skill's canonical name."""
    tax = tax or default()
    name = tax.canonical(skill) or skill.strip()
    if not name:
        raise ValueError("No skill given.")
    r = resume.model_copy(deep=True)
    for kind, ei, bi in places:
        entries = r.experience if kind == "experience" else r.projects
        if not (0 <= ei < len(entries) and 0 <= bi < len(entries[ei].bullets)):
            raise ValueError(f"No bullet {kind} #{ei + 1}.{bi + 1}.")
        b = entries[ei].bullets[bi]
        if name not in b.tags:
            b.tags.append(name)
    listed = {tax.canonical(i) or i for g in r.skills for i in g.items}
    if not places and name not in listed:
        if not r.skills:
            r.skills.append(SkillGroup(name="Skills", items=[]))
        r.skills[_home_group(name, r.skills, tax)].items.append(name)
    return r, name


def tailor(resume: Resume, job: Job, *, tax: Taxonomy | None = None,
           embedder: Embedder | None = None, max_projects: int = 3) -> TailorResult:
    tax = tax or default()
    profile = analyze(job, tax)
    sc = _Scorer(profile, tax, embedder)
    changes: list[str] = []
    r = resume.model_copy(deep=True)

    for kind, attr in (("headline", "headlines"), ("summary", "summaries")):
        options: list[Variant] = getattr(r, attr)
        chosen = _pick_variant(options, profile.role, sc)
        if chosen is not None:
            if chosen is not options[0]:
                changes.append(f"Chose the {kind} written for {', '.join(chosen.roles) or 'any role'}.")
            setattr(r, attr, [chosen])

    for e in r.experience:
        picked = [_choose_bullet(b, sc) for b in e.bullets]
        swapped = sum(1 for _, changed in picked if changed)
        bullets = [b for b, _ in picked]
        ordered = sorted(bullets, key=lambda b: -sc.bullet(b))
        if swapped:
            changes.append(f"{e.title}, {e.company}: used a better-fitting wording for {swapped} bullet(s).")
        if [b.text for b in ordered] != [b.text for b in bullets]:
            changes.append(f"{e.title}, {e.company}: moved the most relevant bullets to the top.")
        e.bullets = ordered

    projects: list[Project] = []
    for p in r.projects:
        p.bullets = [_choose_bullet(b, sc)[0] for b in p.bullets]
        projects.append(p)
    ranked = sorted(projects, key=lambda p: -(sc.text(p.name, p.tags) + sum(sc.bullet(b) for b in p.bullets)))
    kept = ranked[:max_projects]
    if [p.name for p in kept] != [p.name for p in projects[:max_projects]]:
        changes.append("Projects: led with " + ", ".join(p.name for p in kept) + ".")
    dropped = [p.name for p in ranked[max_projects:]]
    if dropped:
        changes.append("Projects: left out " + ", ".join(dropped) + " (least relevant).")
    r.projects = kept

    if r.skills:
        printed = set(tax.find(printed_text(r)))
        for skill in _declared_unlisted(r, printed, profile, tax):
            r.skills[_home_group(skill, r.skills, tax)].items.append(skill)
            changes.append(f"Skills: listed {skill}, which you tagged on your work but never printed.")
        before_order = [i for g in r.skills for i in g.items]
        r.skills = _order_skills(r.skills, profile, tax)
        if [i for g in r.skills for i in g.items] != before_order:
            changes.append("Skills: put the ones this job asks for first.")

    return TailorResult(
        resume=r,
        role=profile.role,
        before=score(resume, job, tax, profile),
        after=score(r, job, tax, profile),
        changes=changes,
    )
