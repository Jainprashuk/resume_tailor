"""
PDF -> Resume. Users upload a PDF; tailoring works on structured data.

1. pdfplumber extracts the text. No text layer (a scan or photo) is an error,
   not a guess.
2. A local model (qwen3:8b via Ollama) splits it into the Resume shape,
   told to copy text exactly.
3. Code checks the model against the PDF, because the parsed resume is the
   "truth" every later step is held to:
     - a bullet must appear in the PDF (whitespace ignored), or nearly so
       with the same numbers and no skill the PDF text lacks; otherwise it
       is dropped and reported
     - a skill item must appear in the PDF, else dropped
     - names, employers, titles and schools that don't appear are flagged
4. Tags. A project's tech list becomes that project's tags (the user wrote
   it). Bullet tags start empty: which skills a bullet really used is the
   user's call, made once on the review screen from the suggestions here.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass, field

from .pipeline.validate import numbers
from .schema import Basics, Bullet, Education, Experience, Project, Resume, SkillGroup, Variant
from .skills import Taxonomy, default

PARSE_MODEL = os.environ.get("RT_PARSE_MODEL", "qwen3:8b")
OLLAMA_URL = os.environ.get("RT_OLLAMA_URL", "http://localhost:11434")
MAX_TEXT = 15000


class ParseError(Exception):
    """The PDF could not be read or structured; the message is for the user."""


SYSTEM = """You convert resume text into JSON. Copy text EXACTLY as written: same words, same numbers, same punctuation.
Never fix, shorten, merge, summarise or add anything. Join a bullet that wraps over several lines into one string.
Leave out any field the resume does not have (use "" or []).

Return JSON with exactly these keys:
{
 "basics": {"name": "", "email": "", "phone": "", "location": "", "links": [""]},
 "headline": "the short title line under the name, if any",
 "summary": "the summary / profile / objective paragraph, if any",
 "experience": [{"company": "", "title": "", "location": "", "start": "", "end": "", "bullets": [""]}],
 "projects": [{"name": "", "link": "", "tech": ["technologies listed for this project"], "bullets": [""]}],
 "skills": [{"name": "group name, e.g. Languages", "items": [""]}],
 "education": [{"school": "", "degree": "", "start": "", "end": "", "details": ""}],
 "certifications": [""]
}"""


@dataclass
class ParseResult:
    resume: Resume
    suggestions: dict[str, list[str]]       # "experience.0.1" -> skills to offer as tags
    named: dict[str, list[str]]             # "experience.0.1" -> skills the bullet's text already names
    declared: list[str]                      # every skill the resume names (for the tag picker)
    dropped: list[dict] = field(default_factory=list)   # {where, text, reason}
    flagged: list[str] = field(default_factory=list)
    pages: int = 0
    chars: int = 0
    seconds: float = 0.0


# ── text ─────────────────────────────────────────────────────────────────────

def extract_text(pdf: bytes) -> tuple[str, int]:
    import pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            pages = [p.extract_text() or "" for p in doc.pages]
    except Exception as e:  # noqa: BLE001 -- pdfminer raises many types
        raise ParseError(f"Could not read this file as a PDF ({e.__class__.__name__}).") from e
    text = "\n".join(pages).strip()
    if len(re.sub(r"\s", "", text)) < 200:
        raise ParseError("This PDF has almost no selectable text (probably a scan or an image). "
                         "Export it from Word / Google Docs as a PDF and upload that.")
    return text, len(pages)


def _flat(s: str) -> str:
    """Lowercase, compatibility-normalised, no whitespace or bullet glyphs."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[•▪●◦‣∙·]", "", s)
    return re.sub(r"\s+", "", s)


def _in_source(s: str, flat_src: str) -> bool:
    f = _flat(s)
    return bool(f) and f in flat_src


def _near_source(s: str, src_lines: list[str]) -> str | None:
    """The source span (1-4 consecutive lines) that best matches `s`, if close."""
    target = _flat(s)
    best, best_r = None, 0.0
    for i in range(len(src_lines)):
        for k in range(1, 5):
            span = " ".join(src_lines[i:i + k])
            r = difflib.SequenceMatcher(None, target, _flat(span), autojunk=False).ratio()
            if r > best_r:
                best, best_r = span, r
    return best if best_r >= 0.9 else None


_HEADINGS = re.compile(r"^\s*(experience|work experience|employment|projects?|skills|technical skills|education|"
                       r"certifications?|achievements|awards|publications|summary|profile)\s*:?\s*$", re.I | re.M)


def _region(text: str, start_at: str, stops: list[str]) -> str:
    """The text from `start_at` to the next of `stops` or the next section heading."""
    low = text.lower()
    i = low.find(start_at.lower())
    if i < 0:
        return ""
    j = len(text)
    for stop in stops:
        k = low.find(stop.lower(), i + len(start_at))
        if 0 <= k < j:
            j = k
    m = _HEADINGS.search(text, i + len(start_at))
    if m and m.start() < j:
        j = m.start()
    return text[i:j]


# ── model ────────────────────────────────────────────────────────────────────

def ollama_structure(text: str, model: str = PARSE_MODEL, url: str = OLLAMA_URL) -> dict:
    body = {"model": model, "stream": False, "format": "json", "think": False,
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": text[:MAX_TEXT]}]}
    req = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            reply = json.load(r)["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise ParseError(f"The local model ({model}) is not available: {e}. Is Ollama running?") from e
    try:
        return json.loads(reply[reply.find("{"): reply.rfind("}") + 1])
    except json.JSONDecodeError as e:
        raise ParseError("The model returned something that isn't JSON. Try again.") from e


# ── assemble + verify ────────────────────────────────────────────────────────

def _s(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def _list(v) -> list:
    return v if isinstance(v, list) else []


def build(data: dict, text: str, tax: Taxonomy | None = None) -> ParseResult:
    tax = tax or default()
    flat_src = _flat(text)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    src_skills = set(tax.find(text))
    dropped: list[dict] = []
    flagged: list[str] = []

    def bullet(raw, where: str) -> Bullet | None:
        t = re.sub(r"^[•▪●◦‣∙·\-*]\s*", "", _s(raw))
        if len(t) < 3:
            return None
        if _in_source(t, flat_src):
            return Bullet(text=t)
        span = _near_source(t, lines)
        if span and numbers(t) <= numbers(span) and set(tax.find(t)) <= set(tax.find(span)):
            return Bullet(text=t)
        dropped.append({"where": where, "text": t,
                        "reason": "not found in the PDF" if not span else "differs from the PDF (numbers or skills)"})
        return None

    def check(value: str, what: str) -> str:
        if value and not _in_source(value, flat_src):
            flagged.append(f"{what} {value!r} doesn't appear in the PDF; check it.")
        return value

    b = data.get("basics") or {}
    name = check(_s(b.get("name")), "Name") or "Unknown"
    basics = Basics(name=name, email=_s(b.get("email")), phone=_s(b.get("phone")),
                    location=_s(b.get("location")), links=[_s(x) for x in _list(b.get("links")) if _s(x)])

    experience = []
    for i, e in enumerate(_list(data.get("experience"))):
        if not isinstance(e, dict):
            continue
        company, title = _s(e.get("company")), _s(e.get("title"))
        if not (company or title):
            continue
        check(company, "Employer"), check(title, "Title")
        bl = [x for j, raw in enumerate(_list(e.get("bullets")))
              if (x := bullet(raw, f"{company or title}, bullet {j + 1}"))]
        experience.append(Experience(company=company or title, title=title or company,
                                     location=_s(e.get("location")), start=_s(e.get("start")),
                                     end=_s(e.get("end")), bullets=bl))

    projects = []
    raw_projects = [p for p in _list(data.get("projects")) if isinstance(p, dict) and _s(p.get("name"))]
    names = [_s(p.get("name")) for p in raw_projects]
    for p in raw_projects:
        name_p = _s(p.get("name"))
        check(name_p, "Project")
        # A project's tech counts only if it is written in that project's own
        # part of the PDF -- not borrowed from the Skills section.
        region = _region(text, name_p, [n for n in names if n != name_p])
        region = re.sub(r"\S*(https?://|www\.|\.(com|io|dev|app|org|net|in|me)\b)\S*", " ", region)  # a link isn't a skill
        region_skills = set(tax.find(region))
        tech = []
        for t in _list(p.get("tech")):
            c = tax.canonical(_s(t))
            if not c or c in tech:
                continue
            if c in region_skills:
                tech.append(c)
            else:
                dropped.append({"where": f"{name_p}, tech", "text": _s(t),
                                "reason": "not written in this project's part of the PDF"})
        bl = [x for j, raw in enumerate(_list(p.get("bullets")))
              if (x := bullet(raw, f"{name_p}, bullet {j + 1}"))]
        projects.append(Project(name=name_p, link=_s(p.get("link")), bullets=bl, tags=tech))

    skills = []
    for g in _list(data.get("skills")):
        if not isinstance(g, dict):
            continue
        items = []
        for it in _list(g.get("items")):
            it = _s(it)
            if not it:
                continue
            if _in_source(it, flat_src):
                items.append(it)
            else:
                dropped.append({"where": "Skills", "text": it, "reason": "not found in the PDF"})
        if items:
            skills.append(SkillGroup(name=_s(g.get("name")) or "Skills", items=items))

    education = []
    for ed in _list(data.get("education")):
        if isinstance(ed, dict) and _s(ed.get("school")):
            check(_s(ed.get("school")), "School")
            education.append(Education(school=_s(ed.get("school")), degree=_s(ed.get("degree")),
                                       start=_s(ed.get("start")), end=_s(ed.get("end")),
                                       details=_s(ed.get("details"))))

    headline, summary = _s(data.get("headline")), _s(data.get("summary"))
    if headline and not summary and (len(headline) > 90 or headline.endswith(".")):
        headline, summary = "", headline   # a sentence is a summary, not a title line
    for v, what in ((headline, "headline"), (summary, "summary")):
        if v and not (_in_source(v, flat_src) or _near_source(v, lines)):
            dropped.append({"where": what.capitalize(), "text": v, "reason": "not found in the PDF"})
    headline = headline if headline and not any(d["text"] == headline for d in dropped) else ""
    summary = summary if summary and not any(d["text"] == summary for d in dropped) else ""

    resume = Resume(
        basics=basics,
        headlines=[Variant(text=headline)] if headline else [],
        summaries=[Variant(text=summary)] if summary else [],
        experience=experience, projects=projects, skills=skills, education=education,
        certifications=[c for c in (_s(x) for x in _list(data.get("certifications"))) if c and _in_source(c, flat_src)],
    )

    # Declared skills: the skills section, project tech, anything named in the text.
    declared: list[str] = []
    for item in [i for g in skills for i in g.items] + [t for p in projects for t in p.tags] + sorted(src_skills):
        c = tax.canonical(item) or item
        if c not in declared:
            declared.append(c)

    # Suggestions per bullet: skills named elsewhere in the same entry (or the
    # project's tech list) that this bullet doesn't already name.
    suggestions: dict[str, list[str]] = {}
    named: dict[str, list[str]] = {}
    for kind, entries in (("experience", experience), ("projects", projects)):
        for i, e in enumerate(entries):
            entry_skills = set(getattr(e, "tags", []))
            for bl in e.bullets:
                entry_skills |= set(tax.find(bl.text))
            for j, bl in enumerate(e.bullets):
                named[f"{kind}.{i}.{j}"] = sorted(tax.find(bl.text))
                s = sorted(entry_skills - set(tax.find(bl.text)))
                if s:
                    suggestions[f"{kind}.{i}.{j}"] = s

    return ParseResult(resume=resume, suggestions=suggestions, named=named, declared=declared,
                       dropped=dropped, flagged=flagged)


def parse_pdf(pdf: bytes, *, structure=None, tax: Taxonomy | None = None) -> ParseResult:
    t0 = time.monotonic()
    text, pages = extract_text(pdf)
    data = (structure or ollama_structure)(text)
    res = build(data, text, tax)
    res.pages, res.chars, res.seconds = pages, len(text), round(time.monotonic() - t0, 1)
    return res
