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
    # A line above the role naming/describing the employer, as written
    # ("Acme — B2B Fintech, Pune"). Printed once for consecutive roles sharing it.
    org_line: str = ""


class Project(BaseModel):
    name: str
    link: str = ""
    bullets: list[Bullet] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    subtitle: str = ""   # "(Error Observability Platform, Python/FastAPI)" without the brackets
    date: str = ""
    meta: str = ""       # other lines under the name, as written ("Stack: … | Live Demo: …")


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
    sections: list[Section] = Field(default_factory=list)
    style: Style | None = None          # None: the built-in template


class Section(BaseModel):
    """Any other section, kept as written (Key Achievements, Awards, Publications...)."""

    title: str
    items: list[str] = Field(default_factory=list)


class Style(BaseModel):
    """The look of the uploaded PDF, so the tailored one can be rebuilt in it.
    Sizes and margins in points. Defaults are the built-in ATS template."""

    pages: int = 0                     # page count of the original (0: unknown)
    page_width: float = 595.3          # A4; US Letter is 612 x 792
    page_height: float = 841.9
    margin_top: float = 40
    margin_right: float = 45
    margin_bottom: float = 40
    margin_left: float = 45
    font: str = "sans"                 # "lm" (bundled Latin Modern), "serif", "sans", or a CSS family name
    body_size: float = 10.5
    line_height: float = 1.35
    name_size: float = 20
    name_case: str = "as-is"           # "as-is" | "upper" | "smallcaps"
    header_align: str = "left"         # name, headline and contact: "left" | "center"
    headline_size: float = 11.5
    headline_bold: bool = False
    contact_size: float = 9.5
    heading_size: float = 11
    heading_bold: bool = True
    heading_upper: bool = True
    heading_rule: bool = True
    heading_color: str = "#111111"
    bullet: str = "•"
    date_style: str = "right"          # "right" (flush right) | "inline" (after a separator)
    date_sep: str = " | "
    role_format: str = "{title} — {company}"   # how a role line names title and employer
    order: list[str] = Field(default_factory=lambda: [
        "summary", "skills", "experience", "projects", "education", "certifications"])
    labels: dict[str, str] = Field(default_factory=dict)   # section key -> heading as written


class Job(BaseModel):
    title: str
    company: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
