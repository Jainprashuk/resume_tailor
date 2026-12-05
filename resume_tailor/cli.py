"""
Command line.

  python -m resume_tailor score  RESUME.json JOB.(json|txt) [--title T]
  python -m resume_tailor tailor RESUME.json JOB.(json|txt) [--title T] [-o DIR] [--embed]

A .txt job is the description alone; give its title with --title.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .ats import ScoreReport, score
from .guard import check
from .render import to_html, to_text
from .schema import Job, Resume
from .tailor import tailor


def _load_job(path: str, title: str | None) -> Job:
    p = Path(path)
    if p.suffix == ".json":
        job = Job.model_validate_json(p.read_text())
        return job.model_copy(update={"title": title}) if title else job
    return Job(title=title or "", description=p.read_text())


def _print_report(label: str, rep: ScoreReport) -> None:
    print(f"{label}: {rep.score}/100  (keywords {rep.coverage:.0%}, title {rep.title_match:.0%}, role {rep.role})")


def _print_detail(rep: ScoreReport) -> None:
    if rep.matched:
        print("  matched: " + ", ".join(rep.matched))
    req = [m for m in rep.missing if not m.preferred]
    pref = [m for m in rep.missing if m.preferred]
    if req:
        print("  missing: " + ", ".join(m.skill for m in req))
    if pref:
        print("  missing (nice to have): " + ", ".join(m.skill for m in pref))
    for w in rep.warnings:
        print(f"  ! {w}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="resume_tailor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "tailor"):
        s = sub.add_parser(name)
        s.add_argument("resume")
        s.add_argument("job")
        s.add_argument("--title")
        if name == "tailor":
            s.add_argument("-o", "--out", default="out")
            s.add_argument("--embed", action="store_true", help="use local embeddings (needs fastembed)")
            s.add_argument("--max-projects", type=int, default=3)
    a = ap.parse_args(argv)

    resume = Resume.model_validate_json(Path(a.resume).read_text())
    job = _load_job(a.job, a.title)

    if a.cmd == "score":
        rep = score(resume, job)
        _print_report("ATS match", rep)
        _print_detail(rep)
        return 0

    embedder = None
    if a.embed:
        from .embed import load_default
        embedder = load_default()
        if embedder is None:
            print("fastembed is not installed; continuing without embeddings.", file=sys.stderr)

    res = tailor(resume, job, embedder=embedder, max_projects=a.max_projects)
    violations = check(resume, res.resume)
    if violations:
        print("Guard rejected the output:", *violations, sep="\n  ", file=sys.stderr)
        return 2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tailored.json").write_text(res.resume.model_dump_json(indent=2))
    (out / "tailored.html").write_text(to_html(res.resume))
    (out / "tailored.txt").write_text(to_text(res.resume))
    (out / "report.json").write_text(json.dumps(
        {"role": res.role, "before": asdict(res.before), "after": asdict(res.after), "changes": res.changes},
        indent=2))

    _print_report("Before", res.before)
    _print_report("After ", res.after)
    _print_detail(res.after)
    if res.changes:
        print("Changes:")
        for c in res.changes:
            print(f"  - {c}")
    print(f"Wrote {out}/tailored.html, tailored.txt, tailored.json, report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
