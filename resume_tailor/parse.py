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
from .schema import Basics, Bullet, Education, Experience, Project, Resume, Section, SkillGroup, Style, Variant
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
 "experience": [{"company": "", "title": "", "location": "", "start": "", "end": "",
                 "company_line": "a separate line above the job title describing the employer, exactly as written, if any",
                 "bullets": [""]}],
 "projects": [{"name": "", "subtitle": "text in brackets after the name, if any", "date": "", "link": "",
               "meta": "any other line under the project name before its bullets (e.g. Stack / links), exactly as written",
               "tech": ["technologies listed for this project"], "bullets": [""]}],
 "skills": [{"name": "group name, e.g. Languages", "items": [""]}],
 "education": [{"school": "", "degree": "", "start": "", "end": "", "details": ""}],
 "certifications": [""],
 "sections": [{"title": "any OTHER section heading as written (achievements, awards, publications...)", "items": [""]}]
}"""


@dataclass
class ParseResult:
    resume: Resume
    suggestions: dict[str, list[str]]       # "experience.0.1" -> skills to offer as tags
    named: dict[str, list[str]]             # "experience.0.1" -> skills the bullet's text already names
    declared: list[str]                      # every skill the resume names (for the tag picker)
    dropped: list[dict] = field(default_factory=list)   # {where, text, reason}
    flagged: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)      # PDF lines not in the parsed resume
    pages: int = 0
    chars: int = 0
    seconds: float = 0.0


# ── text ─────────────────────────────────────────────────────────────────────

def extract_text(pdf: bytes) -> tuple[str, int]:
    import pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            # Word gaps scale with font size: a fixed 3pt tolerance glues words in small text.
            pages = [p.extract_text(x_tolerance_ratio=0.15) or "" for p in doc.pages]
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


# ── clean-up: fields the model put in the wrong place ────────────────────────

def _date_range(v: str):
    from .style import DATE_RANGE
    m = DATE_RANGE.search(v or "")
    if m and len(m.group(0)) >= 0.6 * len(v.strip(" —–-|,()")):
        return m.group("start").strip(), m.group("end").strip()
    return None


def _source_line(fragment: str, lines: list[str]) -> str:
    """The PDF line (or two) that contains `fragment`, verbatim; else ''."""
    f = _flat(fragment)
    if len(f) < 4:
        return ""
    for ln in lines:
        if f in _flat(ln):
            return ln
    for a, b in zip(lines, lines[1:]):
        if f in _flat(a + " " + b):
            return a + " " + b
    return ""


def fix_experience(e: dict, lines: list[str]) -> dict:
    """Put a role's fields back where they belong, whatever the model did:
    dates can sit in any field (alone or glued on with a separator), the
    employer line can land in company/start, the title can carry the company."""
    from .style import DATE_RANGE
    keys = ("company", "title", "location", "start", "end", "company_line")
    v = {k: _s(e.get(k)) for k in keys}
    # Non-date text in start/end is usually the employer line.
    for k in ("start", "end"):
        if v[k] and not re.search(r"\d{4}|present|current|now", v[k], re.I):
            v["company_line"] = v["company_line"] or v[k]
            v[k] = ""
    m = DATE_RANGE.search(v["start"])
    if m and not v["end"]:
        v["start"], v["end"] = m.group("start").strip(), m.group("end").strip()
    if not re.search(r"\d{4}", v["start"]):
        for k in ("title", "company", "location", "company_line", "end"):
            m = DATE_RANGE.search(v[k])
            if m:
                v["start"], v["end"] = m.group("start").strip(), m.group("end").strip()
                v[k] = (v[k][:m.start()].rstrip(" |,—–-(") + " " + v[k][m.end():].lstrip(" |,—–-)")).strip()
                break
    # The same dates repeated inside the title or company (model kept them twice).
    for k in ("title", "company", "location"):
        m = DATE_RANGE.search(v[k])
        if m:
            v[k] = (v[k][:m.start()].rstrip(" |,—–-(") + " " + v[k][m.end():].lstrip(" |,—–-)")).strip()
    # "Acme — B2B Fintech, Pune" in company: that's the employer line.
    if re.search(r"\s[—–|]\s|,\s", v["company"]) and len(v["company"]) > 25:
        v["company_line"] = v["company_line"] or v["company"]
        v["company"] = ""
    if v["company_line"]:
        v["company_line"] = _source_line(v["company_line"], lines) or v["company_line"]
        head = re.split(r"\s+[—–|]\s+|,\s", v["company_line"], maxsplit=1)[0].strip()
        v["company"] = v["company"] or head
    # "Software Engineer, StrideOne" with the company known: keep the title only.
    c = v["company"]
    if c and v["title"] and v["title"] != c:
        for sep in (", ", " at ", " @ ", " | ", " — ", " – ", " - "):
            if v["title"].endswith(sep + c):
                v["title"] = v["title"][: -len(sep + c)].strip()
            elif v["title"].startswith(c + sep):
                v["title"] = v["title"][len(c + sep):].strip()
    return {**e, **v}


def fix_project(p: dict, lines: list[str]) -> dict:
    name, sub, date = _s(p.get("name")), _s(p.get("subtitle")), _s(p.get("date"))
    m = re.match(r"^(.*?)\s*\(([^)]*)\)\s*(?:[—–-]\s*(.+))?$", name)
    if m and sub and _flat(m.group(2)) == _flat(sub.strip("()[] ")):
        name, date = m.group(1).strip(), date or (m.group(3) or "").strip()   # subtitle repeated in the name
    elif m and (not sub or re.fullmatch(r"[\s—–-]*\d{4}.*", sub)):
        name, inner, tail = m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()
        if re.fullmatch(r"[\s—–-]*(\d{4}.*)", sub or ""):
            date = date or re.sub(r"^[\s—–-]+", "", sub)
        sub, date = inner, date or tail
    if re.fullmatch(r"[\s—–-]*\d{4}.*", sub or ""):
        date, sub = date or re.sub(r"^[\s—–-]+", "", sub), ""
    date = re.sub(r"^[\s—–-]+", "", date)
    meta = _s(p.get("meta"))
    if meta:
        meta = _source_line(meta, lines) or meta
    return {**p, "name": name, "subtitle": sub, "date": date, "meta": meta}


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
        e = fix_experience(e, lines)
        company, title = _s(e.get("company")), _s(e.get("title"))
        if not (company or title):
            continue
        check(company, "Employer"), check(title, "Title")
        bl = [x for j, raw in enumerate(_list(e.get("bullets")))
              if (x := bullet(raw, f"{company or title}, bullet {j + 1}"))]
        org = _s(e.get("company_line"))
        if not org and company:
            # The model may skip the employer line; find it in the PDF: starts with the
            # company, isn't the role line, has no dates.
            from .style import DATE_RANGE
            for ln in lines:
                if (ln.lower().startswith(company.lower() + " ") and len(ln) > len(company) + 8
                        and (not title or title.lower() not in ln.lower()) and not DATE_RANGE.search(ln)
                        and re.search(r"\s[—–|-]\s|,", ln)):
                    org = ln
                    break
        if org and not (_in_source(org, flat_src) or _near_source(org, lines)):
            dropped.append({"where": f"{company or title}, employer line", "text": org, "reason": "not found in the PDF"})
            org = ""
        experience.append(Experience(company=company or title, title=title or company,
                                     location=_s(e.get("location")), start=_s(e.get("start")),
                                     end=_s(e.get("end")), bullets=bl, org_line=org))

    projects = []
    raw_projects = [fix_project(p, lines) for p in _list(data.get("projects")) if isinstance(p, dict) and _s(p.get("name"))]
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
        def verbatim(v: str, what: str) -> str:
            if v and not (_in_source(v, flat_src) or _near_source(v, lines)):
                dropped.append({"where": f"{name_p}, {what}", "text": v, "reason": "not found in the PDF"})
                return ""
            return v
        subtitle = verbatim(_s(p.get("subtitle")).strip("()[] "), "subtitle")
        meta = verbatim(_s(p.get("meta")), "details line")
        projects.append(Project(name=name_p, link=_s(p.get("link")), bullets=bl, tags=tech,
                                subtitle=subtitle, date=_s(p.get("date")), meta=meta))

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
            school, details = _s(ed.get("school")), _s(ed.get("details"))
            check(school, "School")
            line = _source_line(school, lines)
            if details and line and _flat(details) in _flat(line) and _flat(_s(ed.get("degree"))) not in _flat(line):
                school, details = line, ""          # "University, City | CGPA: 8/10" exactly as printed
            education.append(Education(school=school, degree=_s(ed.get("degree")),
                                       start=_s(ed.get("start")), end=_s(ed.get("end")), details=details))

    headline, summary = _s(data.get("headline")), _s(data.get("summary"))
    if headline and not summary and (len(headline) > 90 or headline.endswith(".")):
        headline, summary = "", headline   # a sentence is a summary, not a title line
    for v, what in ((headline, "headline"), (summary, "summary")):
        if v and not (_in_source(v, flat_src) or _near_source(v, lines)):
            dropped.append({"where": what.capitalize(), "text": v, "reason": "not found in the PDF"})
    headline = headline if headline and not any(d["text"] == headline for d in dropped) else ""
    summary = summary if summary and not any(d["text"] == summary for d in dropped) else ""

    sections = []
    for sec in _list(data.get("sections")):
        if not isinstance(sec, dict) or not _s(sec.get("title")):
            continue
        title = _s(sec.get("title"))
        items = [x.text for j, raw in enumerate(_list(sec.get("items")))
                 if (x := bullet(raw, f"{title}, item {j + 1}"))]
        if items:
            sections.append(Section(title=title, items=items))

    resume = Resume(
        basics=basics,
        headlines=[Variant(text=headline)] if headline else [],
        summaries=[Variant(text=summary)] if summary else [],
        experience=experience, projects=projects, skills=skills, education=education,
        certifications=[c for c in (_s(x) for x in _list(data.get("certifications"))) if c and _in_source(c, flat_src)],
        sections=sections,
    )

    declared, named, suggestions = suggest(resume, tax, extra_text=text)
    missed = not_captured(resume, lines)
    return ParseResult(resume=resume, suggestions=suggestions, named=named, declared=declared,
                       dropped=dropped, flagged=flagged, missed=missed)


def role_format(resume: Resume, text: str) -> str:
    """How role lines name title and employer, read from the first role whose
    title and company share a line: "{title}, {company}", "{company} | {title}"..."""
    for e in resume.experience:
        if not e.title or not e.company or e.title == e.company:
            continue
        for line in text.splitlines():
            low = line.lower()
            t, c = low.find(e.title.lower()), low.find(e.company.lower())
            if t < 0 or c < 0:
                continue
            if t < c and 0 <= c - (t + len(e.title)) <= 5:
                return "{title}" + line[t + len(e.title):c] + "{company}"
            if c < t and 0 <= t - (c + len(e.company)) <= 5:
                return "{company}" + line[c + len(e.company):t] + "{title}"
        return "{title}"          # the employer is on its own line, not the role line
    return Style().role_format


def apply_style(res: ParseResult, style: Style, text: str) -> None:
    """Attach the PDF's look; align extra sections with the headings as written."""
    style.role_format = role_format(res.resume, text)
    for sec in res.resume.sections:
        for key, label in style.labels.items():
            if key.startswith("section:") and label.lower() == sec.title.lower():
                sec.title = label
    # A heading the model didn't return as a section keeps its slot only if the section exists.
    have = {f"section:{x.title}" for x in res.resume.sections}
    style.order = [k for k in style.order if not k.startswith("section:") or k in have] + \
                  [k for k in sorted(have) if k not in style.order]
    res.resume.style = style


def not_captured(resume: Resume, lines: list[str]) -> list[str]:
    """PDF lines whose words mostly don't appear anywhere in the parsed resume,
    so nothing goes missing silently. Headings and very short lines are ignored."""
    from .style import section_key
    words = set(re.findall(r"[a-z0-9]+", json.dumps(resume.model_dump(exclude={"style"}), ensure_ascii=False).lower()))
    out = []
    for ln in lines:
        toks = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", ln).lower())
        if len(toks) < 3 or section_key(ln):
            continue
        if sum(t in words for t in toks) / len(toks) < 0.7:
            out.append(ln)
    return out


def suggest(resume: Resume, tax: Taxonomy | None = None, extra_text: str = ""
            ) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]]]:
    """(declared skills, skills each bullet names, tag suggestions per bullet).
    Suggestions are skills named elsewhere in the same job or in the project's
    tech list -- offered, never applied: the user confirms what each bullet used."""
    tax = tax or default()
    from .ats import printed_text
    declared: list[str] = []
    src = set(tax.find(extra_text or printed_text(resume)))
    for item in [i for g in resume.skills for i in g.items] + [t for p in resume.projects for t in p.tags] + sorted(src):
        c = tax.canonical(item) or item
        if c not in declared:
            declared.append(c)
    named: dict[str, list[str]] = {}
    suggestions: dict[str, list[str]] = {}
    for kind, entries in (("experience", resume.experience), ("projects", resume.projects)):
        for i, e in enumerate(entries):
            entry_skills = set(getattr(e, "tags", []))
            for bl in e.bullets:
                entry_skills |= set(tax.find(bl.text)) | {tax.canonical(t) or t for t in bl.tags}
            for j, bl in enumerate(e.bullets):
                own = set(tax.find(bl.text))
                named[f"{kind}.{i}.{j}"] = sorted(own)
                s = sorted(entry_skills - own - set(bl.tags))
                if s:
                    suggestions[f"{kind}.{i}.{j}"] = s
    return declared, named, suggestions


def parse_pdf(pdf: bytes, *, structure=None, tax: Taxonomy | None = None) -> ParseResult:
    from .style import extract_style

    t0 = time.monotonic()
    text, pages = extract_text(pdf)
    data = (structure or ollama_structure)(text)
    res = build(data, text, tax)
    try:
        apply_style(res, extract_style(pdf), text)
    except Exception as e:  # noqa: BLE001 -- the look is a nicety; never fail the import over it
        res.flagged.append(f"Couldn't read the PDF's layout ({e.__class__.__name__}); using the standard template.")
    res.pages, res.chars, res.seconds = pages, len(text), round(time.monotonic() - t0, 1)
    return res
