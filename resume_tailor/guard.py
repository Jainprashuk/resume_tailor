"""
The no-fabrication guard: a tailored resume may only contain what the original
declared. Tier 0 satisfies it by construction; it exists for the tiers that
generate text (a fine-tuned model), where it is the line between "tailored"
and "made up". Run it on every output before anything is sent.

Checks:
  - identity, employers, titles, dates and education are unchanged
  - every headline, summary and bullet is one you wrote (text or a variant),
    unless `allow_rephrase` -- then a rephrased line may not name any skill
    the original resume never mentioned
  - every listed skill was printed or tagged somewhere in the original
"""

from __future__ import annotations

from .ats import printed_text
from .schema import Resume
from .skills import Taxonomy, default


def _declared_skills(r: Resume, tax: Taxonomy) -> set[str]:
    text = [printed_text(r)]
    for h in [*r.headlines, *r.summaries]:
        text.append(h.text)
    for b in [*(b for e in r.experience for b in e.bullets), *(b for p in r.projects for b in p.bullets)]:
        text += b.candidates()
        text += b.tags
    for p in r.projects:
        text += p.tags
    return set(tax.find("\n".join(text)))


def _written_lines(r: Resume) -> set[str]:
    lines = {v.text for v in [*r.headlines, *r.summaries]}
    for b in [*(b for e in r.experience for b in e.bullets), *(b for p in r.projects for b in p.bullets)]:
        lines |= set(b.candidates())
    return lines


def check(original: Resume, tailored: Resume, *, tax: Taxonomy | None = None,
          allow_rephrase: bool = False) -> list[str]:
    """Violations, empty when the tailored resume is clean."""
    tax = tax or default()
    v: list[str] = []

    if tailored.basics != original.basics:
        v.append("Contact details changed.")
    if tailored.education != original.education:
        v.append("Education changed.")
    if tailored.certifications and not set(tailored.certifications) <= set(original.certifications):
        v.append("Certifications added.")
    if tailored.sections != original.sections:
        v.append("Other sections (achievements, awards...) changed.")
    orig_meta = {p.name: (p.subtitle, p.date, p.meta, p.link) for p in original.projects}
    for p in tailored.projects:
        if p.name in orig_meta and (p.subtitle, p.date, p.meta, p.link) != orig_meta[p.name]:
            v.append(f"Project details changed: {p.name!r}.")
    if [e.org_line for e in tailored.experience] != [e.org_line for e in original.experience]:
        v.append("Employer lines changed.")

    orig_roles = [(e.company, e.title, e.start, e.end) for e in original.experience]
    new_roles = [(e.company, e.title, e.start, e.end) for e in tailored.experience]
    if new_roles != orig_roles:
        v.append("Employers, titles or dates changed, or a role was added/removed.")

    orig_projects = {p.name for p in original.projects}
    for p in tailored.projects:
        if p.name not in orig_projects:
            v.append(f"Project added: {p.name!r}.")

    declared = _declared_skills(original, tax)
    written = _written_lines(original)
    lines = [h.text for h in [*tailored.headlines, *tailored.summaries]]
    lines += [b.text for e in tailored.experience for b in e.bullets]
    lines += [b.text for p in tailored.projects for b in p.bullets]
    for line in lines:
        if line in written:
            continue
        if not allow_rephrase:
            v.append(f"Line not written by you: {line[:80]!r}.")
            continue
        new = set(tax.find(line)) - declared
        if new:
            v.append(f"Rephrased line claims undeclared skill(s) {sorted(new)}: {line[:80]!r}.")

    for g in tailored.skills:
        for item in g.items:
            c = tax.canonical(item)
            if c and c not in declared:
                v.append(f"Skill listed but never declared: {item}.")
            elif not c and item not in {i for og in original.skills for i in og.items}:
                v.append(f"Unknown skill added: {item}.")
    return v
