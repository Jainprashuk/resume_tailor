"""
Dataset pipeline CLI. Run the stages in order; each reads the previous one's
output from --dir (default: datasets/).

  python -m resume_tailor.pipeline collect --linkedin PATH [--naukri PATH] [--ats PATH ...] [--fetch]
  python -m resume_tailor.pipeline seed    [--resume PATH ...] [--synthetic N]
  python -m resume_tailor.pipeline pair    [--per-seed 4]
  python -m resume_tailor.pipeline generate [--limit N] [--rpm 25]     # needs TEACHER_* env
  python -m resume_tailor.pipeline filter
  python -m resume_tailor.pipeline review  [--n 20]
  python -m resume_tailor.pipeline export
  python -m resume_tailor.pipeline stats
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import collect as C
from . import seeds as S
from . import stages as T
from .teacher import TeacherError, from_env


def _print(stats) -> None:
    print(json.dumps(dict(stats), indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="resume_tailor.pipeline")
    ap.add_argument("--dir", default="datasets", help="where stage files live")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--linkedin", type=Path)
    c.add_argument("--naukri", type=Path)
    c.add_argument("--ats", type=Path, nargs="*", default=[])
    c.add_argument("--fetch", action="store_true", help="download Lever/Greenhouse descriptions")

    s = sub.add_parser("seed")
    s.add_argument("--resume", type=Path, nargs="*", default=[])
    s.add_argument("--synthetic", type=int, default=0)

    p = sub.add_parser("pair")
    p.add_argument("--per-seed", type=int, default=4)

    g = sub.add_parser("generate")
    g.add_argument("--limit", type=int)
    g.add_argument("--rpm", type=float, default=0, help="max requests per minute (free tiers need this)")
    g.add_argument("--repairs", type=int, default=1, help="retries with the rejection reasons as feedback")

    sub.add_parser("filter")
    r = sub.add_parser("review")
    r.add_argument("--n", type=int, default=20)
    sub.add_parser("export")
    sub.add_parser("stats")

    a = ap.parse_args(argv)
    d = Path(a.dir)
    f = {k: d / f"{k}.jsonl" for k in ("jds", "seeds", "pairs", "raw", "clean", "rejected", "review")}

    if a.cmd == "collect":
        def raw():
            if a.linkedin:
                yield from C.from_linkedin(a.linkedin)
            if a.naukri:
                yield from C.from_naukri(a.naukri)
            if a.ats:
                yield from C.from_ats(a.ats, a.fetch)
        _print(C.collect(raw(), f["jds"]))

    elif a.cmd == "seed":
        rows = {r["id"]: r for r in T.read_jsonl(f["seeds"])}  # keep earlier seeds
        for path in a.resume:
            for r in S.from_resume(path):
                rows[r["id"]] = r
        if a.synthetic:
            teacher = from_env()
            try:
                for r in S.synthetic(teacher, a.synthetic, seed=len(rows) + 7):
                    rows[r["id"]] = r
                    T.write_jsonl(f["seeds"], rows.values())  # saved as made: a crash keeps them
            except TeacherError as e:
                print(f"stopped: {e}", file=sys.stderr)
        T.write_jsonl(f["seeds"], rows.values())
        _print(Counter(r["source"] for r in rows.values()) | {"total": len(rows)})

    elif a.cmd == "pair":
        seeds, jds = T.read_jsonl(f["seeds"]), T.read_jsonl(f["jds"])
        if not seeds or not jds:
            print("need seeds.jsonl and jds.jsonl first (run collect and seed)", file=sys.stderr)
            return 1
        pairs = T.pair(seeds, jds, a.per_seed)
        _print({"pairs": T.write_jsonl(f["pairs"], pairs), "seeds": len(seeds), "jds": len(jds)})

    elif a.cmd == "generate":
        seeds = {r["id"]: r for r in T.read_jsonl(f["seeds"])}
        jds = {r["id"]: r for r in T.read_jsonl(f["jds"])}
        try:
            teacher = from_env()
        except TeacherError as e:
            print(e, file=sys.stderr)
            return 1
        _print(T.generate(T.read_jsonl(f["pairs"]), seeds, jds, teacher, f["raw"], a.limit, a.rpm, a.repairs))

    elif a.cmd == "filter":
        _print(T.filter_raw(f["raw"], f["clean"], f["rejected"]))

    elif a.cmd == "review":
        _print(T.review(f["clean"], f["review"], a.n))

    elif a.cmd == "export":
        _print(T.export(f["clean"], f["review"], d / "export"))

    elif a.cmd == "stats":
        out = {k: len(T.read_jsonl(v)) for k, v in f.items()}
        raw = T.read_jsonl(f["raw"])
        if raw:
            out["clean_rate"] = round(out["clean"] / len(raw), 3)
            out["teachers"] = dict(Counter(r["teacher"] for r in raw))
        _print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
