"""
Render a (tailored) resume as ATS-friendly HTML and plain text.

ATS-friendly means: one column, standard section headings, real text (no
images, icons, tables or text boxes), common fonts. The HTML has print CSS for
A4; `to_pdf` renders the same HTML server-side with WeasyPrint (text-based PDF,
so ATS parsers read it). WeasyPrint needs Pango: `brew install pango`.
"""

from __future__ import annotations

from html import escape as e

from .schema import Resume

_CSS = """
@page { size: A4; margin: 14mm 16mm; }
* { box-sizing: border-box; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 10.5pt; line-height: 1.35;
       color: #111; max-width: 780px; margin: 24px auto; padding: 0 16px; }
h1 { font-size: 20pt; margin: 0; }
.headline { font-size: 11.5pt; margin: 2px 0 4px; }
.contact { font-size: 9.5pt; margin-bottom: 10px; }
h2 { font-size: 11pt; text-transform: uppercase; letter-spacing: .04em;
     border-bottom: 1px solid #333; margin: 14px 0 6px; padding-bottom: 2px; }
.row { display: flex; justify-content: space-between; gap: 12px; font-weight: bold; }
.sub { font-style: italic; margin-bottom: 2px; }
ul { margin: 2px 0 8px 18px; padding: 0; }
li { margin: 1px 0; }
p { margin: 0 0 6px; }
@media print { body { margin: 0; padding: 0; max-width: none; } }
"""


def _dates(start: str, end: str) -> str:
    return " – ".join(x for x in (start, end) if x)


def to_html(r: Resume) -> str:
    b = r.basics
    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           f"<title>{e(b.name)} – Resume</title><style>{_CSS}</style></head><body>",
           f"<h1>{e(b.name)}</h1>"]
    if r.headlines:
        out.append(f"<div class='headline'>{e(r.headlines[0].text)}</div>")
    contact = [x for x in (b.email, b.phone, b.location, *b.links) if x]
    if contact:
        out.append(f"<div class='contact'>{' | '.join(e(c) for c in contact)}</div>")
    if r.summaries:
        out.append(f"<h2>Summary</h2><p>{e(r.summaries[0].text)}</p>")
    if r.skills:
        out.append("<h2>Skills</h2>")
        for g in r.skills:
            out.append(f"<p><strong>{e(g.name)}:</strong> {e(', '.join(g.items))}</p>")
    if r.experience:
        out.append("<h2>Experience</h2>")
        for x in r.experience:
            out.append(f"<div class='row'><span>{e(x.title)} — {e(x.company)}</span>"
                       f"<span>{e(_dates(x.start, x.end))}</span></div>")
            if x.location:
                out.append(f"<div class='sub'>{e(x.location)}</div>")
            out.append("<ul>" + "".join(f"<li>{e(bl.text)}</li>" for bl in x.bullets) + "</ul>")
    if r.projects:
        out.append("<h2>Projects</h2>")
        for p in r.projects:
            link = f" — {e(p.link)}" if p.link else ""
            out.append(f"<div class='row'><span>{e(p.name)}{link}</span></div>")
            out.append("<ul>" + "".join(f"<li>{e(bl.text)}</li>" for bl in p.bullets) + "</ul>")
    if r.education:
        out.append("<h2>Education</h2>")
        for ed in r.education:
            title = ", ".join(x for x in (ed.degree, ed.school) if x)
            out.append(f"<div class='row'><span>{e(title)}</span><span>{e(_dates(ed.start, ed.end))}</span></div>")
            if ed.details:
                out.append(f"<p>{e(ed.details)}</p>")
    if r.certifications:
        out.append("<h2>Certifications</h2><ul>"
                   + "".join(f"<li>{e(c)}</li>" for c in r.certifications) + "</ul>")
    out.append("</body></html>")
    return "\n".join(out)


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
            lines.append(p.name + (f" — {p.link}" if p.link else ""))
            lines += [f"- {bl.text}" for bl in p.bullets]
    if r.education:
        section("Education")
        for ed in r.education:
            lines.append(", ".join(x for x in (ed.degree, ed.school) if x)
                         + (f"  ({_dates(ed.start, ed.end)})" if ed.start or ed.end else ""))
    if r.certifications:
        section("Certifications")
        lines += [f"- {c}" for c in r.certifications]
    return "\n".join(lines) + "\n"


def to_pdf(r: Resume) -> bytes:
    """The resume as a text-based A4 PDF (same layout as `to_html`)."""
    try:
        from weasyprint import HTML
    except ImportError as exc:  # pragma: no cover -- depends on the machine
        raise RuntimeError("PDF output needs WeasyPrint: pip install '.[pdf]' (and brew install pango)") from exc
    return HTML(string=to_html(r)).write_pdf()   # PDF title comes from the HTML <title>
