"""
Stage 1 -- collect job descriptions into datasets/jds.jsonl.

Sources (all optional, use what you have):
  linkedin  jobleads' data/leads.json         hiring posts, ~1.3k chars each
  naukri    an Outreach export of naukrijobs  (descriptions are often snippets)
  ats       an Outreach export of jobpostings (Lever/Greenhouse); titles only,
            so --fetch pulls each full description from the board's public API

Every JD is cleaned of emails, phone numbers and URLs (the model needs the
requirements, not who posted them), kept only if it reads as a tech role
(>= MIN_SKILLS known skills, >= MIN_CHARS), and deduplicated on its text.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..jd import analyze
from ..schema import Job
from ..skills import default
from .quality import clean_title

MIN_SKILLS = 3
MIN_CHARS = 200

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s-]{8,}\d)(?!\d)")
_URL = re.compile(r"https?://\S+|www\.\S+|lnkd\.in/\S+")
_TAG = re.compile(r"<[^>]+>")
_TECH_TITLE = re.compile(
    r"engineer|developer|sde|programmer|frontend|front-end|backend|back-end|full[- ]?stack|"
    r"software|web|mobile|android|ios|devops|sre|data|ml\b|machine learning|architect",
    re.I,
)


def clean(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<\s*(br|/p|/li|/h\d|/div)\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<\s*li\s*>", "\n- ", text, flags=re.I)
    text = _TAG.sub(" ", text)
    text = _URL.sub("", text)
    text = _EMAIL.sub("", text)
    text = _PHONE.sub("", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _none(v) -> str:
    return "" if v in (None, "None", "null") else str(v)


def post_title(body: str, fallback: str) -> str:
    """A post's first short line that reads like a job title, else `fallback`.
    Posts often open with a hook ("A certificate is a piece of paper...")."""
    for line in body.splitlines()[:12]:
        line = line.strip(" -*•|:#🚀🚨📢🔥✨💼")
        if 6 <= len(line) <= 120 and _TECH_TITLE.search(line):
            return clean_title(line) or line
    return clean_title(fallback) or fallback


def from_linkedin(path: Path) -> Iterator[dict]:
    leads = json.loads(Path(path).read_text())["leads"].values()
    for x in leads:
        if not x.get("hiring") or x.get("rejected"):
            continue
        yield {"source": "linkedin", "source_id": x.get("ext_id", ""),
               "title": post_title(x.get("body") or "", _none(x.get("title"))),
               "company": _none(x.get("company")),
               "description": x.get("body") or "", "tags": []}


def _jsonl(path: Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def from_naukri(path: Path) -> Iterator[dict]:
    for x in _jsonl(path):
        if x.get("deleted"):
            continue
        yield {"source": "naukri", "source_id": x.get("sourceKey", ""),
               "title": x.get("title", ""), "company": x.get("company", ""),
               "description": x.get("description", ""), "tags": x.get("tags") or []}


def _get_json(url: str, timeout: float = 20.0) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "resume-tailor-dataset/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def _fetch_ats(x: dict) -> str:
    token, sid = x.get("boardToken"), x.get("sourceId")
    if not (token and sid):
        return ""
    if x.get("source") == "lever":
        d = _get_json(f"https://api.lever.co/v0/postings/{token}/{sid}")
        if not d:
            return ""
        parts = [d.get("descriptionPlain", "")]
        for lst in d.get("lists", []):
            parts.append(lst.get("text", ""))
            parts.append(lst.get("content", ""))
        parts.append(d.get("additionalPlain", ""))
        return "\n".join(p for p in parts if p)
    if x.get("source") == "greenhouse":
        d = _get_json(f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs/{sid}")
        return (d or {}).get("content", "")
    return ""


def from_ats(paths: Iterable[Path], fetch: bool, delay: float = 0.5,
             log=print) -> Iterator[dict]:
    by_key: dict[str, dict] = {}
    for p in paths:
        for x in _jsonl(p):
            if _TECH_TITLE.search(x.get("title", "")) and not x.get("deleted"):
                by_key.setdefault(x.get("sourceKey") or x.get("url", ""), x)
    tech = list(by_key.values())
    if not fetch:
        log(f"ats: {len(tech)} tech titles found; rerun with --fetch to download their descriptions")
        return
    log(f"ats: fetching {len(tech)} descriptions ...")
    for i, x in enumerate(tech, 1):
        desc = _fetch_ats(x)
        if i % 25 == 0:
            log(f"  {i}/{len(tech)}")
        time.sleep(delay)
        if desc:
            yield {"source": x.get("source", "ats"), "source_id": x.get("sourceKey", ""),
                   "title": x.get("title", ""), "company": x.get("company", ""),
                   "description": desc, "tags": []}


def collect(raw: Iterable[dict], out: Path, log=print) -> dict:
    tax = default()
    kept, stats = [], {"seen": 0, "short": 0, "not_tech": 0, "duplicate": 0}
    hashes: set[str] = set()
    for x in raw:
        stats["seen"] += 1
        desc = clean(x["description"])
        if len(desc) < MIN_CHARS:
            stats["short"] += 1
            continue
        job = Job(title=clean(x["title"])[:200], company=x["company"], description=desc, tags=x["tags"])
        profile = analyze(job, tax)
        if len(profile.skills) < MIN_SKILLS:
            stats["not_tech"] += 1
            continue
        h = hashlib.sha1(re.sub(r"\W+", "", desc.lower())[:600].encode()).hexdigest()[:16]
        if h in hashes:
            stats["duplicate"] += 1
            continue
        hashes.add(h)
        kept.append({"id": f"jd_{h}", "source": x["source"], "title": job.title,
                     "company": job.company, "description": desc, "tags": job.tags,
                     "role": profile.role, "skills": profile.skills})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    stats["kept"] = len(kept)
    roles: dict[str, int] = {}
    for k in kept:
        roles[k["role"]] = roles.get(k["role"], 0) + 1
    stats["roles"] = dict(sorted(roles.items(), key=lambda kv: -kv[1]))
    return stats
