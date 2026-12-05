"""
The resume and job shapes everything else works on.

A resume is stored as structured data, never as a PDF: tailoring rewrites the
data and the PDF is rendered from it. The one idea that makes tailoring cheap
is the Bullet: each holds the same fact framed several ways (`variants`), and
tailoring only ever *chooses* among what you wrote. That is also why it cannot
invent experience -- see guard.py.

`Job` mirrors the fields Outreach already stores on NaukriJob (title, company,
description, tags), so a harvested job maps across without translation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Bullet(BaseModel):
    text: str
    # The same fact, framed for different roles. Never a new fact.
    variants: list[str] = Field(default_factory=list)
    # Skills this bullet demonstrates that its text may not name. Not printed;
    # used for ranking, and to surface a skill you declared but never listed.
    tags: list[str] = Field(default_factory=list)

    def candidates(self) -> list[str]:
        return [self.text, *self.variants]


class Experience(BaseModel):
    company: str
    title: str
    location: str = ""
    start: str = ""
    end: str = ""
    bullets: list[Bullet] = Field(default_factory=list)


class Project(BaseModel):
    name: str
    link: str = ""
    bullets: list[Bullet] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class SkillGroup(BaseModel):
    name: str
    items: list[str] = Field(default_factory=list)


class Education(BaseModel):
    school: str
    degree: str = ""
    start: str = ""
    end: str = ""
    details: str = ""


class Variant(BaseModel):
    """A headline or summary, with the role families it suits (empty = any)."""

    text: str
    roles: list[str] = Field(default_factory=list)


class Basics(BaseModel):
    name: str
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    basics: Basics
    headlines: list[Variant] = Field(default_factory=list)
    summaries: list[Variant] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    skills: list[SkillGroup] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class Job(BaseModel):
    title: str
    company: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
