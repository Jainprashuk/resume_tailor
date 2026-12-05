import json
from pathlib import Path

import pytest

from resume_tailor.pipeline import collect as C
from resume_tailor.pipeline.__main__ import main
from resume_tailor.pipeline.prompt import parse_reply
from resume_tailor.pipeline.validate import numbers, validate

EX = Path(__file__).parent.parent / "examples"

TASK = {
    "job_title": "Frontend Developer",
    "role": "frontend",
    "wanted": ["React", "TypeScript", "Accessibility"],
    "bullets": [
        {"text": "Built the onboarding flow used by 40k+ users, cutting drop-off by 18%.",
         "may_mention": ["React", "TypeScript", "Node.js"]},
        {"text": "Mentored 2 junior developers.", "may_mention": []},
    ],
}
GOOD = ["Built the React + TypeScript onboarding flow used by 40k+ users, cutting drop-off by 18%.",
        "Mentored 2 junior developers."]


def test_good_rewrite_passes():
    assert validate(TASK, GOOD) == []


@pytest.mark.parametrize("bad,why", [
    ([GOOD[0].replace("React", "GraphQL"), GOOD[1]], "may not"),
    ([GOOD[0].replace("React + TypeScript", "Node.js"), GOOD[1]], "didn't ask for"),
    ([GOOD[0].replace("18%", "25%"), GOOD[1]], "numbers"),
    ([GOOD[0], "Mentored 2 junior developers and led a team of 6."], "numbers"),
    ([GOOD[0]], "expected 2"),
    ([GOOD[0], "I mentored 2 junior developers."], "first person"),
    ([b["text"] for b in TASK["bullets"]], "unchanged"),
    ([GOOD[0] + " " + "x" * 200, GOOD[1]], "chars"),
])
def test_bad_rewrites_rejected(bad, why):
    reasons = validate(TASK, bad)
    assert any(why in r for r in reasons), reasons


def test_unchanged_is_fine_when_nothing_to_surface():
    task = {**TASK, "wanted": ["Kafka"]}
    assert validate(task, [b["text"] for b in TASK["bullets"]]) == []


def test_numbers_ignore_skill_names():
    assert numbers("Moved assets to S3 and charts to D3.js, 40% faster") == {"40"}


def test_parse_reply_tolerates_fences():
    assert parse_reply('```json\n{"bullets": ["a", "b"]}\n```') == ["a", "b"]
    assert parse_reply("no json here") is None
    assert parse_reply('{"bullets": [1, 2]}') is None


def test_clean_strips_contact_details():
    text = "Mail hr@acme.com or call +91 98765 43210. Apply: https://lnkd.in/x <b>React</b>"
    out = C.clean(text)
    assert "@" not in out and "98765" not in out and "http" not in out
    assert "React" in out and "<b>" not in out


def test_end_to_end_with_stub(tmp_path, monkeypatch):
    monkeypatch.setenv("TEACHER_MODEL", "stub")
    jd = {"id": "jd_1", "source": "t", "title": "Frontend Developer", "company": "", "description": "",
          "tags": [], "role": "frontend",
          "skills": {"React": 3.0, "TypeScript": 1.5, "Jest": 1.0}}
    (tmp_path / "jds.jsonl").write_text(json.dumps(jd) + "\n")
    d = ["--dir", str(tmp_path)]
    assert main(d + ["seed", "--resume", str(EX / "resume.example.json"), "--synthetic", "3"]) == 0
    assert main(d + ["pair", "--per-seed", "1"]) == 0
    assert main(d + ["generate"]) == 0
    assert main(d + ["generate"]) == 0          # resumes: nothing left to do
    assert main(d + ["filter"]) == 0
    assert main(d + ["export"]) == 0

    raw = (tmp_path / "raw.jsonl").read_text().splitlines()
    pairs = (tmp_path / "pairs.jsonl").read_text().splitlines()
    assert len(raw) == len(pairs)               # no duplicates after the rerun
    rows = [json.loads(x) for name in ("train", "val", "test")
            for x in (tmp_path / "export" / f"{name}.jsonl").read_text().splitlines()]
    assert rows
    roles = [m["role"] for m in rows[0]["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert parse_reply(rows[0]["messages"][2]["content"])
