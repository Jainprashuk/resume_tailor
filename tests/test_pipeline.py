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


def test_rewording_without_new_skill_rejected():
    out = [GOOD[0], "Coached 2 junior developers."]
    assert any("rewords without adding" in r for r in validate(TASK, out))


def test_seed_mask_and_restore_rules():
    from resume_tailor.pipeline.seeds import _parse_seed

    p = {"stack": ["React", "Redis", "Node.js"]}

    def parse(*bullets):
        return _parse_seed(json.dumps({"title": "Engineer", "bullets": [
            {"full": f, "plain": pl} for f, pl in bullets]}), p)

    ok = ("Cut API latency by 40% with Redis caching in Node.js.", "Cut API latency by 40% with caching.")
    good = ("Built the cart page in React for 20k users.", "Built the cart page for 20k users.")
    seed = parse(ok, good)
    assert set(seed["bullets"][0]["tags"]) == {"Redis", "Node.js"}
    assert seed["bullets"][0]["text"] == ok[1] and seed["bullets"][0]["full"] == ok[0]

    bad = [
        ("Built the cart page for 20k users.", "Built the cart page for 20k users."),          # no tech to restore
        ("Built the cart page in Angular for 20k users.", "Built the cart page for 20k users."),  # off-stack tech
        ("Built the cart page in React for 20k users.", "Built the React cart page for 20k users."),  # mask leaked
        ("Built the cart page in React for 20k users.", "Built the cart page for 25k users."),  # facts differ
    ]
    for b in bad:
        s = parse(ok, good, b)
        assert len(s["bullets"]) == 2, b


def test_reference_reaches_teacher_not_student():
    from resume_tailor.pipeline.prompt import teacher_message, user_message

    task = {**TASK, "bullets": [{**TASK["bullets"][0], "reference": "Built it with React."}, TASK["bullets"][1]]}
    assert "reference" in teacher_message(task)
    assert "reference" not in user_message(task)


def test_revert_cosmetic_restores_reworded_bullets():
    from resume_tailor.pipeline.validate import revert_cosmetic

    out = revert_cosmetic(TASK, [GOOD[0], "Coached 2 junior developers."])
    assert out == GOOD and validate(TASK, out) == []


def _stub_export(tmp_path, monkeypatch):
    monkeypatch.setenv("TEACHER_MODEL", "stub")
    jd = {"id": "jd_1", "source": "t", "title": "Frontend Developer", "company": "", "description": "",
          "tags": [], "role": "frontend", "skills": {"React": 3.0, "TypeScript": 1.5, "Jest": 1.0}}
    (tmp_path / "jds.jsonl").write_text(json.dumps(jd) + "\n")
    d = ["--dir", str(tmp_path)]
    for cmd in (["seed", "--resume", str(EX / "resume.example.json"), "--synthetic", "6"],
                ["pair", "--per-seed", "1"], ["generate"], ["filter"], ["export"]):
        assert main(d + cmd) == 0
    return d


def test_evaluate_scores_teacher_answers_as_passing(tmp_path, monkeypatch):
    from resume_tailor.pipeline.evaluate import evaluate

    _stub_export(tmp_path, monkeypatch)
    rows = [json.loads(x) for n in ("train", "val", "test")
            for x in (tmp_path / "export" / f"{n}.jsonl").read_text().splitlines()]
    answers = {r["messages"][1]["content"]: r["messages"][2]["content"] for r in rows}

    perfect = evaluate(rows, lambda m: answers[m[1]["content"]])     # replays the teacher
    assert perfect["pass_rate"] == 1.0 and perfect["json_ok"] == 1.0
    assert perfect["surfaced_per_example"] == perfect["teacher_surfaced_per_example"]

    garbage = evaluate(rows, lambda m: "sorry, I can't help")
    assert garbage["pass_rate"] == 0.0 and garbage["json_ok"] == 0.0


def test_bundle_is_self_contained(tmp_path, monkeypatch):
    import subprocess
    import sys
    import zipfile

    d = _stub_export(tmp_path, monkeypatch)
    assert main(d + ["bundle"]) == 0
    with zipfile.ZipFile(tmp_path / "kaggle_upload.zip") as z:
        names = z.namelist()
        z.extractall(tmp_path / "unzipped")
    assert "data/train.jsonl" in names and "code/resume_tailor/data/skills.json" in names
    assert not any("__pycache__" in n or "/web/" in n for n in names)

    # The notebook's import path: only the bundle's code dir on sys.path.
    code = tmp_path / "unzipped" / "code"
    probe = ("import sys; sys.path.insert(0, sys.argv[1]); "
             "from resume_tailor.pipeline.evaluate import evaluate; "
             "import resume_tailor; print(resume_tailor.__file__)")
    out = subprocess.run([sys.executable, "-I", "-c", probe, str(code)],
                         capture_output=True, text=True, check=True).stdout
    assert str(code) in out


def test_notebook_cells_parse():
    import ast

    nb = json.loads((Path(__file__).parent.parent / "notebooks" / "finetune_kaggle.ipynb").read_text())
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "\n".join(l for l in "".join(c["source"]).splitlines()
                            if not l.lstrip().startswith(("%", "!")))
            ast.parse(src)
