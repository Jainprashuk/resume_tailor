"""
Read the look of a resume PDF into a `Style`, so the tailored resume can be
rebuilt in it: page size, margins, fonts and sizes, how the name/headline/
contact block is set, heading style (case, weight, rule, colour), section
order and the user's own heading names, bullet glyph, where dates go.

Everything is measured from pdfplumber's per-character data. Anything that
can't be measured keeps the template default.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from statistics import median

from .schema import Style

SECTION_PATTERNS = [
    ("summary", r"(professional |career )?(summary|profile|objective)|about( me)?"),
    ("skills", r"(technical |core |key )?skills( & tools| and tools)?|technologies|tech(nical)? stack|core competencies"),
    ("experience", r"(work |professional |relevant )?experience|employment( history)?|work history"),
    ("projects", r"(personal |key |selected |academic )?projects"),
    ("education", r"education|academics?|academic background"),
    ("certifications", r"certifications?|certificates|licen[cs]es( (&|and) certifications)?"),
]
EXTRA = (r"(key )?achievements|awards( (&|and) achievements)?|honou?rs( (&|and) awards)?|publications|activities|"
         r"leadership|volunteer(ing)?( experience)?|languages|interests|extra[- ]?curricular( activities)?|"
         r"positions? of responsibility|patents?|hobbies")
MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DATE_RANGE = re.compile(rf"(?P<start>(?:{MONTH}\s+)?\d{{4}})\s*[–—-]\s*"
                        rf"(?P<end>(?:{MONTH}\s+)?\d{{4}}|present|current|now|ongoing)", re.I)
BULLETS = "•–-▪●◦‣∙·*➢►✓■"


def section_key(text: str) -> str | None:
    t = re.sub(r"\s+", " ", text.strip().strip(":").strip()).lower()
    if not t or len(t) > 45:
        return None
    for key, pat in SECTION_PATTERNS:
        if re.fullmatch(pat, t):
            return key
    if re.fullmatch(EXTRA, t):
        return "section:" + text.strip().strip(":").strip()
    return None


def _font_key(fontname: str) -> str:
    base = fontname.split("+")[-1]
    low = base.lower().replace(" ", "")
    if any(k in low for k in ("lmroman", "cmr", "cmu", "latinmodern", "sfrm", "cmbx", "lmsans") ) and "sans" not in low:
        return "lm"
    for needle, fam in (("georgia", "Georgia"), ("times", "Times New Roman"), ("palatino", "Palatino"),
                        ("garamond", "Garamond"), ("cambria", "serif"), ("bookantiqua", "Palatino"),
                        ("helvetica", "Helvetica"), ("arial", "Arial"), ("verdana", "Verdana"),
                        ("calibri", "sans"), ("roboto", "sans"), ("opensans", "sans"), ("lato", "sans"),
                        ("sourcesans", "sans"), ("inter", "sans")):
        if needle in low:
            return fam
    return "serif" if ("serif" in low and "sans" not in low) or "roman" in low else "sans"


def _hex(color) -> str:
    try:
        c = [float(x) for x in (color if isinstance(color, (list, tuple)) else [color])]
    except (TypeError, ValueError):
        return "#000000"
    if len(c) == 1:
        rgb = [c[0]] * 3
    elif len(c) == 3:
        rgb = c
    elif len(c) == 4:
        k = c[3]
        rgb = [(1 - x) * (1 - k) for x in c[:3]]
    else:
        return "#000000"
    return "#" + "".join(f"{max(0, min(255, round(x * 255))):02x}" for x in rgb)


def _dominant(chars: list[dict]) -> tuple[str, float]:
    c = Counter((ch["fontname"], round(ch["size"], 1)) for ch in chars if ch["text"].strip())
    return c.most_common(1)[0][0] if c else ("", 0.0)


def extract_style(pdf: bytes) -> Style:
    import pdfplumber

    s = Style()
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        pages = doc.pages
        p0 = pages[0]
        s.page_width, s.page_height = round(float(p0.width), 1), round(float(p0.height), 1)
        s.pages = len(pages)
        all_chars = [ch for p in pages for ch in p.chars if ch["text"].strip()]
        if not all_chars:
            return s
        body_font, body_size = _dominant(all_chars)
        s.font = _font_key(body_font)
        s.body_size = body_size

        # Margins (top from the first page; bottom mirrors top if the page is full).
        # Content width: from the text, widened by full-width rules (short text may not reach the margin).
        # Horizontal edges cover drawn lines and the edges of thin boxes (some tools draw rules as rectangles).
        flat_rules = [r for p in pages for r in p.horizontal_edges]
        x0 = min([ch["x0"] for ch in all_chars] + [r["x0"] for r in flat_rules if r["x1"] - r["x0"] > 0.5 * float(p0.width)])
        x1 = max([ch["x1"] for ch in all_chars] + [r["x1"] for r in flat_rules if r["x1"] - r["x0"] > 0.5 * float(p0.width)])
        top = min(ch["top"] for ch in p0.chars if ch["text"].strip())
        s.margin_left = round(max(14.0, x0), 1)
        s.margin_right = round(max(14.0, s.page_width - x1), 1)
        s.margin_top = round(max(14.0, top - 2), 1)
        bottom_gap = min(float(p.height) - max(ch["bottom"] for ch in p.chars if ch["text"].strip())
                         for p in pages if any(ch["text"].strip() for ch in p.chars))
        s.margin_bottom = round(max(14.0, min(bottom_gap, s.margin_top + 10)), 1)

        lines = []
        for pi, p in enumerate(pages):
            for ln in p.extract_text_lines(return_chars=True, strip=True):
                if ln["text"].strip():
                    ln["page"] = pi
                    lines.append(ln)
        rules = [(pi, r) for pi, p in enumerate(pages) for r in p.horizontal_edges
                 if (r["x1"] - r["x0"]) > 0.4 * (x1 - x0)]

        # Headings: short lines naming a known section, set apart by weight/size/case.
        headings = []
        for i, ln in enumerate(lines):
            key = section_key(ln["text"])
            if not key:
                continue
            f, size = _dominant(ln["chars"])
            if "bold" in f.lower() or size > body_size + 0.4 or ln["text"].isupper():
                headings.append((i, key, ln, f, size))
        if headings:
            _, _, hl, hf, hsize = headings[0]
            s.heading_size = hsize
            s.heading_bold = "bold" in hf.lower() or "black" in hf.lower() or "semibold" in hf.lower()
            s.heading_upper = hl["text"].isupper()
            s.heading_color = _hex(hl["chars"][0].get("non_stroking_color"))
            s.heading_rule = any(pi == hl["page"] and hl["bottom"] - 3 <= r["top"] <= hl["bottom"] + 9
                                 for pi, r in rules)
            s.order, s.labels = [], {}
            for _, key, ln, _, _ in headings:
                if key not in s.order:
                    s.order.append(key)
                    s.labels[key] = ln["text"].strip().strip(":")

        # Header block: name, then headline, then contact lines, before the first heading.
        first_heading = headings[0][0] if headings else min(len(lines), 6)
        header = lines[:first_heading]
        if header:
            name = header[0]
            nf, nsize = _dominant(name["chars"])
            s.name_size = max(round(max(ch["size"] for ch in name["chars"]), 1), body_size)
            if "caps" in nf.lower() or "smallcap" in nf.lower():
                s.name_case = "smallcaps"
            elif name["text"].isupper() and len(name["text"]) > 3:
                s.name_case = "upper"
            left_gap = name["x0"] - x0
            right_gap = x1 - name["x1"]
            s.header_align = "center" if left_gap > 20 and abs(left_gap - right_gap) < 0.12 * (x1 - x0) else "left"
            rest = header[1:]
            if rest and not re.search(r"@|\+?\d[\d\s-]{7,}|linkedin|github|http", rest[0]["text"], re.I):
                hf, hsize = _dominant(rest[0]["chars"])
                s.headline_size, s.headline_bold = hsize, "bold" in hf.lower()
                rest = rest[1:]
            if rest:
                s.contact_size = _dominant([ch for ln in rest for ch in ln["chars"]])[1]

        # Bullet glyph: the most common first character of body lines.
        firsts = Counter(ln["text"].strip()[0] for ln in lines if ln["text"].strip()[0] in BULLETS)
        if firsts and firsts.most_common(1)[0][1] >= 2:
            s.bullet = firsts.most_common(1)[0][0]

        # Dates: flush right (a wide gap, ending at the right margin) or inline after a separator.
        for ln in lines:
            m = DATE_RANGE.search(ln["text"])
            if not m or m.start() == 0:
                continue
            before = ln["text"][:m.start()].rstrip()
            ends_right = abs(ln["x1"] - x1) < 6
            # Find the char where the date starts, to measure the gap before it.
            date_chars = [ch for ch in ln["chars"] if ch["text"].strip()]
            n_before = len(re.sub(r"\s", "", before))
            gap = (date_chars[n_before]["x0"] - date_chars[n_before - 1]["x1"]) if 0 < n_before < len(date_chars) else 0
            if ends_right and gap > 18:
                s.date_style = "right"
            else:
                s.date_style = "inline"
                sep = before[-1:] if before else ""
                s.date_sep = {"|": " | ", "—": " — ", "–": " – ", ",": ", ", "·": " · ", "•": " • "}.get(sep, " | ")
            break

        # Line height: typical baseline step between consecutive body-size lines.
        steps = [b["top"] - a["top"] for a, b in zip(lines, lines[1:])
                 if a["page"] == b["page"] and abs(_dominant(a["chars"])[1] - body_size) < 0.3
                 and 0 < b["top"] - a["top"] < 2.2 * body_size]
        if len(steps) >= 3:
            s.line_height = round(min(1.6, max(1.05, median(steps) / body_size)), 2)
    return s
