"""
Render a (tailored) resume as HTML, PDF and plain text.

One template, driven by `Resume.style`: with no style it is the built-in
ATS-friendly layout; with the style read from an uploaded PDF (parse.py) it
rebuilds that PDF's look -- page size, margins, fonts, heading style, section
order and names, bullet glyph, where dates go.

Always ATS-friendly: one column, real text, standard headings, no tables or
images. `to_pdf` uses WeasyPrint (needs Pango: `brew install pango`).
"""

from __future__ import annotations

from html import escape as e
from pathlib import Path

from .schema import Resume, Style

FONTS = Path(__file__).resolve().parent / "fonts"
DEFAULT_ORDER = ["summary", "skills", "experience", "projects", "education", "certifications"]
DEFAULT_LABELS = {"summary": "Summary", "skills": "Skills", "experience": "Experience", "projects": "Projects",
                  "education": "Education", "certifications": "Certifications"}
SERIF = {"serif", "lm", "Georgia", "Times New Roman", "Times", "Garamond", "Cambria", "Palatino", "Book Antiqua"}


def _family(font: str) -> str:
    if font == "lm":
        return '"LMRoman", "Latin Modern Roman", Georgia, serif'
    if font == "serif":
        return 'Georgia, "Times New Roman", serif'
    if font == "sans":
        return "Arial, Helvetica, sans-serif"
    return f'"{font}", ' + ('Georgia, serif' if font in SERIF else 'Arial, Helvetica, sans-serif')


def _css(s: Style, font_base: str) -> str:
    faces = ""
    if s.font == "lm":
        faces = "".join(
            f'@font-face {{ font-family: "{fam}"; src: url("{font_base}{f}.otf"); font-weight: {w}; font-style: {st}; }}\n'
            for fam, f, w, st in (("LMRoman", "lmroman10-regular", "normal", "normal"),
                                  ("LMRoman", "lmroman10-bold", "bold", "normal"),
                                  ("LMRoman", "lmroman10-italic", "normal", "italic"),
                                  ("LMRomanCaps", "lmromancaps10-regular", "normal", "normal")))
    if s.name_case == "smallcaps" and s.font == "lm":
        name_case = 'font-family: "LMRomanCaps", "LMRoman", serif; font-weight: normal;'
    elif s.name_case == "smallcaps":
        name_case = "font-variant: small-caps;"
    elif s.name_case == "upper":
        name_case = "text-transform: uppercase;"
    else:
        name_case = ""
    content_w = s.page_width - s.margin_left - s.margin_right
    return f"""{faces}
@page {{ size: {s.page_width}pt {s.page_height}pt;
        margin: {s.margin_top}pt {s.margin_right}pt {s.margin_bottom}pt {s.margin_left}pt; }}
* {{ box-sizing: border-box; }}
body {{ font-family: {_family(s.font)}; font-size: {s.body_size}pt; line-height: {s.line_height};
       color: #000; margin: 0; }}
@media screen {{ body {{ max-width: {content_w}pt; margin: 24px auto; padding: 0 12px; }} }}
.name {{ font-size: {s.name_size}pt; line-height: 1.15; text-align: {s.header_align}; font-weight: bold; {name_case} }}
.headline {{ font-size: {s.headline_size}pt; text-align: {s.header_align}; font-weight: {"bold" if s.headline_bold else "normal"};
            margin-top: 1pt; }}
.contact {{ font-size: {s.contact_size}pt; text-align: {s.header_align}; }}
h2 {{ font-size: {s.heading_size}pt; font-weight: {"bold" if s.heading_bold else "normal"};
     text-transform: {"uppercase" if s.heading_upper else "none"}; letter-spacing: {".04em" if s.heading_upper else "0"};
     color: {s.heading_color}; margin: 0.6em 0 0.2em; padding-bottom: 1pt; line-height: 1.2;
     border-bottom: {"0.5pt solid #000" if s.heading_rule else "0"}; }}
.entry {{ margin-top: 0.15em; }}
.line {{ display: flex; justify-content: space-between; gap: 12pt; }}
.line .r {{ white-space: nowrap; }}
.sub {{ font-style: italic; }}
ul {{ list-style: none; margin: 0.05em 0 0.25em; padding: 0; }}
li {{ padding-left: 1em; text-indent: -1em; margin: 0.05em 0; }}
li::before {{ content: "{e(s.bullet)}"; display: inline-block; width: 1em; text-indent: 0; padding-left: 0.1em; }}
p {{ margin: 0; }}
"""


def _dates(start: str, end: str) -> str:
    return " – ".join(x for x in (start, end) if x)


def _head(left_html: str, right: str, s: Style) -> str:
    """An entry's first line: bold left part, dates flush right or inline."""
    if not right:
        return f"<div>{left_html}</div>"
    if s.date_style == "inline":
        return f"<div>{left_html}{e(s.date_sep)}{e(right)}</div>"
    return f"<div class='line'><span>{left_html}</span><span class='r'>{e(right)}</span></div>"


def _bullets(items) -> str:
    return "<ul>" + "".join(f"<li>{e(t)}</li>" for t in items) + "</ul>" if items else ""


def _role(title: str, company: str, s: Style) -> str:
    fmt = s.role_format or "{title} — {company}"
    if not company or company == title:
        return title
    return fmt.replace("{title}", title).replace("{company}", company)


def to_html(r: Resume, font_base: str = "/fonts/") -> str:
    s = r.style or Style()
    labels = {**DEFAULT_LABELS, **s.labels}
    b = r.basics
    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           f"<title>{e(b.name)} – Resume</title><style>{_css(s, font_base)}</style></head><body>",
           f"<div class='name'>{e(b.name)}</div>"]
    if r.headlines:
        out.append(f"<div class='headline'>{e(r.headlines[0].text)}</div>")
    first = [x for x in (b.location, b.phone, b.email) if x]
    if r.style and b.links and first:
        out.append(f"<div class='contact'>{' | '.join(map(e, first))}</div>")
        out.append(f"<div class='contact'>{' | '.join(map(e, b.links))}</div>")
    elif first or b.links:
        out.append(f"<div class='contact'>{' | '.join(e(c) for c in [b.email, b.phone, b.location, *b.links] if c)}</div>")

    def heading(key: str) -> str:
        return f"<h2>{e(labels.get(key, key))}</h2>"

    blocks: dict[str, str] = {}
    if r.summaries:
        blocks["summary"] = heading("summary") + f"<p>{e(r.summaries[0].text)}</p>"
    if r.skills:
        blocks["skills"] = heading("skills") + "".join(
            f"<div><strong>{e(g.name)}:</strong> {e(', '.join(g.items))}</div>" for g in r.skills)
    if r.experience:
        parts, prev_org = [heading("experience")], None
        for x in r.experience:
            if x.org_line and x.org_line != prev_org:
                org = x.org_line
                if x.company and org.startswith(x.company):
                    org_html = f"<strong>{e(x.company)}</strong>{e(org[len(x.company):])}"
                else:
                    org_html = e(org)
                parts.append(f"<div class='entry'>{org_html}</div>")
            prev_org = x.org_line
            parts.append("<div class='entry'>" if not x.org_line else "<div>")
            parts.append(_head(f"<strong>{e(_role(x.title, x.company, s))}</strong>", _dates(x.start, x.end), s))
            if x.location and x.location not in x.org_line:
                parts.append(f"<div class='sub'>{e(x.location)}</div>")
            parts.append(_bullets(bl.text for bl in x.bullets) + "</div>")
        blocks["experience"] = "".join(parts)
    if r.projects:
        parts = [heading("projects")]
        for p in r.projects:
            left = f"<strong>{e(p.name)}</strong>"
            if p.subtitle:
                left += f" ({e(p.subtitle)})"
            if p.link and p.link not in p.meta:
                left += f" — {e(p.link)}"
            if p.date and s.date_style == "inline":
                left, right = left + f" — {e(p.date)}", ""
            else:
                right = p.date
            parts.append("<div class='entry'>" + _head(left, right, s))
            if p.meta:
                parts.append(f"<div>{e(p.meta)}</div>")
            parts.append(_bullets(bl.text for bl in p.bullets) + "</div>")
        blocks["projects"] = "".join(parts)
    if r.education:
        parts = [heading("education")]
        for ed in r.education:
            top = ed.degree or ed.school
            rest = ", ".join(x for x in ((ed.school if ed.degree else ""), ed.details) if x)
            dates = _dates(ed.start, ed.end)
            if s.date_style == "inline" and dates:
                parts.append(f"<div class='entry'><strong>{e(top)}</strong> — {e(dates)}</div>")
            else:
                parts.append("<div class='entry'>" + _head(f"<strong>{e(top)}</strong>", dates, s) + "</div>")
            if rest:
                parts.append(f"<div>{e(rest)}</div>")
        blocks["education"] = "".join(parts)
    if r.certifications:
        blocks["certifications"] = heading("certifications") + _bullets(r.certifications)
    for sec in r.sections:
        key = f"section:{sec.title}"
        blocks[key] = f"<h2>{e(sec.title)}</h2>" + _bullets(sec.items)

    order = [k for k in (s.order or DEFAULT_ORDER) if k in blocks]
    order += [k for k in blocks if k not in order]          # never drop a section
    out += [blocks[k] for k in order]
    out.append("</body></html>")
    return "\n".join(out)


def to_pdf(r: Resume) -> bytes:
    """The resume as a text-based PDF in its style (default: A4 ATS template).
    Tailoring makes bullets longer; if the result runs past the original's
    page count, type and spacing shrink a little (to 91% at most) to fit."""
    try:
        from weasyprint import HTML
    except ImportError as exc:  # pragma: no cover -- depends on the machine
        raise RuntimeError("PDF output needs WeasyPrint: pip install '.[pdf]' (and brew install pango)") from exc
    base = FONTS.as_uri() + "/"
    doc = HTML(string=to_html(r, font_base=base)).render()
    limit = r.style.pages if r.style else 0
    for scale in (0.97, 0.94, 0.91):
        if not limit or len(doc.pages) <= limit:
            break
        st = r.style.model_copy(update={
            k: round(getattr(r.style, k) * scale, 2)
            for k in ("body_size", "heading_size", "headline_size", "contact_size", "name_size")})
        st.line_height = round(max(1.05, r.style.line_height * (scale + 0.02)), 2)
        doc = HTML(string=to_html(r.model_copy(update={"style": st}), font_base=base)).render()
    return doc.write_pdf()


def to_text(r: Resume) -> str:
    b = r.basics
    lines = [b.name]
    if r.headlines:
        lines.append(r.headlines[0].text)
    lines.append(" | ".join(x for x in (b.email, b.phone, b.location, *b.links) if x))

    def section(name: str) -> None:
        lines.extend(["", name.upper()])

    if r.summaries:
        section("Summary")
        lines.append(r.summaries[0].text)
    if r.skills:
        section("Skills")
        lines += [f"{g.name}: {', '.join(g.items)}" for g in r.skills]
    if r.experience:
        section("Experience")
        for x in r.experience:
            lines.append(f"{x.title} — {x.company}  ({_dates(x.start, x.end)})")
            lines += [f"- {bl.text}" for bl in x.bullets]
    if r.projects:
        section("Projects")
        for p in r.projects:
            lines.append(p.name + (f" ({p.subtitle})" if p.subtitle else "") + (f" — {p.link}" if p.link else ""))
            if p.meta:
                lines.append(p.meta)
            lines += [f"- {bl.text}" for bl in p.bullets]
    if r.education:
        section("Education")
        for ed in r.education:
            lines.append(", ".join(x for x in (ed.degree, ed.school) if x)
                         + (f"  ({_dates(ed.start, ed.end)})" if ed.start or ed.end else ""))
    if r.certifications:
        section("Certifications")
        lines += [f"- {c}" for c in r.certifications]
    for sec in r.sections:
        section(sec.title)
        lines += [f"- {i}" for i in sec.items]
    return "\n".join(lines) + "\n"
