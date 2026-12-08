"""
HTTP API and the local web UI.

  GET  /                    the UI (resume_tailor/web/index.html)
  GET  /health
  POST /score   {resume, job}            -> ScoreReport
  POST /tailor  {resume, job, options}   -> {resume, role, before, after, changes, diff, rewrite?, html?, pdf_base64?}
                options.rewrite: also run the fine-tuned model (Tier 1) after Tier 0
                options.pdf: include the tailored resume as a base64 PDF
  POST /parse   <PDF bytes>               -> {resume, suggestions, declared, report}   (one-time import)
  POST /render/pdf {resume}               -> application/pdf

  UI helpers (read local files; nothing here is meant for Outreach):
  GET  /api/example                      example resume + sample jobs
  GET  /api/my-resume                    my/resume.json if you created it
  POST /api/my-resume {resume}           save it there (local use only)
  POST /api/suggest {resume}             skills each bullet names + tag suggestions (review step)
  GET  /api/model                        is the rewrite model available in Ollama?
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

import base64

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .ats import score
from .guard import check
from .parse import ParseError, parse_pdf, suggest
from .render import to_html, to_pdf
from .rewrite import DEFAULT_MODEL, model_available, rewrite
from .schema import Job, Resume
from .skills import default
from .tailor import claim, tailor

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
DATASETS = Path(os.environ.get("RT_DATASETS", ROOT / "datasets"))

app = FastAPI(title="resume-tailor", version="0.2.0")


class Options(BaseModel):
    max_projects: int = 3
    html: bool = False
    rewrite: bool = False
    pdf: bool = False


class ScoreIn(BaseModel):
    resume: Resume
    job: Job


class TailorIn(ScoreIn):
    options: Options = Options()


class ResumeIn(BaseModel):
    resume: Resume


class Place(BaseModel):
    kind: str            # "experience" | "project"
    entry: int
    bullet: int


class ClaimIn(ResumeIn):
    skill: str
    places: list[Place] = []


MAX_PDF = 5 * 1024 * 1024


def _diff(original: Resume, tier0: Resume, final: Resume, outcomes: dict | None = None) -> list[dict]:
    """Per entry: each printed bullet next to the text you originally wrote.
    `tier0` maps a printed bullet back to its source (by position, since a
    model-written line is not among your variants); `outcomes` says what the
    model did with it."""
    tax = default()
    outcomes = outcomes or {}
    out = []
    pairs = [(o.company, o.bullets, t.bullets, f.bullets)
             for o, t, f in zip(original.experience, tier0.experience, final.experience)]
    by_name = {p.name: p for p in original.projects}
    pairs += [(t.name, by_name[t.name].bullets, t.bullets, f.bullets)
              for t, f in zip(tier0.projects, final.projects) if t.name in by_name]
    for name, orig, picked, printed in pairs:
        rows = []
        for i, (t, b) in enumerate(zip(picked, printed)):
            src = next((o for o in orig if t.text in o.candidates()), None)
            before = src.text if src else t.text
            oc = outcomes.get((name, i))
            rows.append({
                "before": before,
                "after": b.text,
                "changed": b.text != before,
                "moved_from": orig.index(src) if src else i,
                "added_skills": sorted(set(tax.find(b.text)) - set(tax.find(before))),
                "by_model": bool(oc and oc.status == "rewritten"),
                "model_rejected": oc.reasons if oc and oc.status == "rejected" else [],
                "model_attempt": oc.attempt if oc else None,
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
    final, after, changes, rw = res.resume, res.after, list(res.changes), None
    if body.options.rewrite:
        r = rewrite(body.resume, res.resume, body.job)
        final = r.resume
        after = score(final, body.job)
        if r.error:
            changes.append(f"Model rewrite skipped: {r.error}")
        elif r.rewritten:
            changes.append(f"Model ({r.model}) reworded {r.rewritten} bullet(s) to surface the job's skills"
                           + (f"; {r.rejected} attempt(s) broke a rule and kept your wording." if r.rejected else "."))
        sm = r.summary
        if sm and sm.status == "rewritten":
            tax = default()
            added = sorted(set(tax.find(sm.after)) - set(tax.find(sm.before)))
            changes.append(f"Summary: added {', '.join(added)} to your stack; nothing you wrote was removed.")
        rw = {"model": r.model, "rewritten": r.rewritten, "rejected": r.rejected,
              "calls": r.calls, "seconds": r.seconds, "error": r.error,
              "summary": asdict(sm) if sm else None}
    violations = check(body.resume, final, allow_rephrase=body.options.rewrite)
    if violations:
        # Tier 0 cannot trip this, and rewrite() falls back before it would.
        raise HTTPException(status_code=422, detail={"guard": violations})
    out = {
        "resume": final.model_dump(),
        "role": res.role,
        "before": asdict(res.before),
        "after": asdict(after),
        "changes": changes,
        "diff": _diff(body.resume, res.resume, final, r.outcomes if rw else None),
        "rewrite": rw,
    }
    if body.options.html:
        out["html"] = to_html(final)
    if body.options.pdf:
        out["pdf_base64"] = base64.b64encode(to_pdf(final)).decode()
    return out


@app.post("/api/claim")
def claim_route(body: ClaimIn) -> dict:
    """"I have this": add a missing skill the user really has to their resume."""
    try:
        r, name = claim(body.resume, body.skill, [(p.kind, p.entry, p.bullet) for p in body.places])
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"resume": r.model_dump(), "skill": name}


@app.post("/render/pdf")
def render_pdf(body: ResumeIn) -> Response:
    name = "".join(c for c in body.resume.basics.name if c.isalnum() or c in " -").strip().replace(" ", "-") or "resume"
    return Response(to_pdf(body.resume), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}-resume.pdf"'})


@app.post("/parse")
async def parse_route(request: Request) -> dict:
    """Raw PDF bytes in the body (Content-Type: application/pdf)."""
    pdf = await request.body()
    if not pdf:
        raise HTTPException(400, "Send the PDF file as the request body.")
    if len(pdf) > MAX_PDF:
        raise HTTPException(413, "PDF is larger than 5 MB.")
    if not pdf.startswith(b"%PDF"):
        raise HTTPException(415, "That file is not a PDF.")
    try:
        r = parse_pdf(pdf)
    except ParseError as e:
        raise HTTPException(422, str(e)) from e
    return {"resume": r.resume.model_dump(), "suggestions": r.suggestions, "named": r.named, "declared": r.declared,
            "report": {"pages": r.pages, "chars": r.chars, "seconds": r.seconds,
                       "dropped": r.dropped, "flagged": r.flagged, "missed": r.missed}}


@app.get("/api/model")
def model_status() -> dict:
    ok, detail = model_available()
    return {"model": DEFAULT_MODEL, "available": ok, "detail": detail}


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


@app.post("/api/suggest")
def suggest_route(body: ResumeIn) -> dict:
    """Tag suggestions for the review step, for any resume (uploaded, saved, example)."""
    declared, named, suggestions = suggest(body.resume)
    return {"declared": declared, "named": named, "suggestions": suggestions}


@app.post("/api/my-resume")
def save_my_resume(body: ResumeIn) -> dict:
    p = ROOT / "my" / "resume.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(body.resume.model_dump(), indent=2, ensure_ascii=False) + "\n")
    return {"saved": str(p)}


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
