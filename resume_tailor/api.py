"""
HTTP API and the local web UI.

  GET  /                    the UI (resume_tailor/web/index.html)
  GET  /health
  POST /score   {resume, job}            -> ScoreReport
  POST /tailor  {resume, job, options}   -> {resume, role, before, after, changes, diff, html?}

  UI helpers (read local files; nothing here is meant for Outreach):
  GET  /api/example                      example resume + sample jobs
  GET  /api/my-resume                    my/resume.json if you created it
  GET  /api/jobs?role=&q=&offset=&limit= collected JDs (datasets/jds.jsonl)
  GET  /api/jobs/{id}
  GET  /api/pipeline                     dataset stats
  GET  /api/pipeline/samples?kind=clean|rejected&offset=&limit=

Run: uvicorn resume_tailor.api:app --port 8090   then open http://localhost:8090

No auth yet: it is meant to sit on localhost / the private network next to
Outreach, which owns users (shared account store). Add a service token before
exposing it.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .ats import score
from .guard import check
from .render import to_html
from .schema import Job, Resume
from .skills import default
from .tailor import tailor

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
DATASETS = Path(os.environ.get("RT_DATASETS", ROOT / "datasets"))

app = FastAPI(title="resume-tailor", version="0.2.0")


class Options(BaseModel):
    max_projects: int = 3
    html: bool = False


class ScoreIn(BaseModel):
    resume: Resume
    job: Job


class TailorIn(ScoreIn):
    options: Options = Options()


def _diff(original: Resume, tailored: Resume) -> list[dict]:
    """Per entry: each printed bullet next to the text you originally wrote."""
    tax = default()
    out = []
    pairs = [(o.company, o.bullets, t.bullets) for o, t in zip(original.experience, tailored.experience)]
    by_name = {p.name: p for p in original.projects}
    pairs += [(t.name, by_name[t.name].bullets, t.bullets) for t in tailored.projects if t.name in by_name]
    for name, orig, new in pairs:
        rows = []
        for i, b in enumerate(new):
            src = next((o for o in orig if b.text in o.candidates()), None)
            before = src.text if src else b.text
            rows.append({
                "before": before,
                "after": b.text,
                "changed": b.text != before,
                "moved_from": orig.index(src) if src else i,
                "added_skills": sorted(set(tax.find(b.text)) - set(tax.find(before))),
            })
        out.append({"entry": name, "bullets": rows})
    return out


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/score")
def score_route(body: ScoreIn) -> dict:
    return asdict(score(body.resume, body.job))


@app.post("/tailor")
def tailor_route(body: TailorIn) -> dict:
    res = tailor(body.resume, body.job, max_projects=body.options.max_projects)
    violations = check(body.resume, res.resume)
    if violations:
        # Tier 0 cannot trip this; it is here for when a model writes text.
        raise HTTPException(status_code=422, detail={"guard": violations})
    out = {
        "resume": res.resume.model_dump(),
        "role": res.role,
        "before": asdict(res.before),
        "after": asdict(res.after),
        "changes": res.changes,
        "diff": _diff(body.resume, res.resume),
    }
    if body.options.html:
        out["html"] = to_html(res.resume)
    return out


# ── UI helpers ───────────────────────────────────────────────────────────────

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=16)
def _cached(path: str, mtime: float) -> list[dict]:
    return _read_jsonl(Path(path))


def _rows(name: str) -> list[dict]:
    p = DATASETS / f"{name}.jsonl"
    return _cached(str(p), p.stat().st_mtime) if p.exists() else []


@app.get("/api/example")
def example() -> dict:
    ex = ROOT / "examples"
    return {
        "resume": json.loads((ex / "resume.example.json").read_text()),
        "jobs": [json.loads(p.read_text()) for p in sorted(ex.glob("job.*.json"))],
    }


@app.get("/api/my-resume")
def my_resume() -> dict:
    p = ROOT / "my" / "resume.json"
    if not p.exists():
        raise HTTPException(404, "Create my/resume.json (copy examples/resume.example.json).")
    return json.loads(p.read_text())


@app.get("/api/jobs")
def jobs(role: str = "", q: str = "", offset: int = 0, limit: int = 50) -> dict:
    rows = _rows("jds")
    roles = Counter(r["role"] for r in rows)
    if role:
        rows = [r for r in rows if r["role"] == role]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in r["title"].lower() or ql in " ".join(r["skills"]).lower()]
    page = rows[offset:offset + limit]
    return {
        "total": len(rows),
        "roles": dict(roles.most_common()),
        "items": [{"id": r["id"], "title": r["title"], "company": r["company"], "source": r["source"],
                   "role": r["role"], "skills": list(r["skills"])[:8]} for r in page],
    }


@app.get("/api/jobs/{jd_id}")
def job(jd_id: str) -> dict:
    for r in _rows("jds"):
        if r["id"] == jd_id:
            return r
    raise HTTPException(404, "No such job")


@app.get("/api/pipeline")
def pipeline() -> dict:
    counts = {k: len(_rows(k)) for k in ("jds", "seeds", "pairs", "raw", "clean", "rejected", "review")}
    reasons: Counter = Counter()
    for r in _rows("rejected"):
        for reason in r.get("reasons", []):
            reasons[reason.split(":")[0].lstrip("#0123456789 ")] += 1
    raw = _rows("raw")
    return {
        "dir": str(DATASETS),
        "counts": counts,
        "clean_rate": round(counts["clean"] / len(raw), 3) if raw else None,
        "jd_roles": dict(Counter(r["role"] for r in _rows("jds")).most_common()),
        "jd_sources": dict(Counter(r["source"] for r in _rows("jds")).most_common()),
        "seed_sources": dict(Counter(r["source"] for r in _rows("seeds")).most_common()),
        "teachers": dict(Counter(r.get("teacher", "?") for r in raw)),
        "repaired": sum(1 for r in raw if r.get("attempts", 1) > 1),
        "reject_reasons": dict(reasons.most_common()),
    }


@app.get("/api/pipeline/samples")
def samples(kind: str = "clean", offset: int = 0, limit: int = 10) -> dict:
    if kind not in ("clean", "rejected"):
        raise HTTPException(400, "kind must be clean or rejected")
    from .pipeline.prompt import parse_reply

    rows = _rows(kind)
    items = []
    for r in rows[offset:offset + limit]:
        out = r.get("output") or parse_reply(r.get("reply", "")) or []
        items.append({
            "id": r["id"],
            "job_title": r["task"]["job_title"],
            "wanted": r["task"]["wanted"],
            "bullets": [{"before": b["text"], "after": out[i] if i < len(out) else None,
                         "may_mention": b["may_mention"], "reference": b.get("reference")}
                        for i, b in enumerate(r["task"]["bullets"])],
            "reasons": r.get("reasons", []),
            "attempts": r.get("attempts", 1),
        })
    return {"total": len(rows), "items": items}
