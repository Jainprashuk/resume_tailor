import json
from pathlib import Path

import pytest

from resume_tailor import Job, Resume, check, score, tailor
from resume_tailor.jd import analyze
from resume_tailor.render import to_html, to_text
from resume_tailor.skills import default

EX = Path(__file__).parent.parent / "examples"


@pytest.fixture
def resume() -> Resume:
    return Resume.model_validate_json((EX / "resume.example.json").read_text())


@pytest.fixture
def fe_job() -> Job:
    return Job.model_validate_json((EX / "job.frontend.json").read_text())


@pytest.fixture
def be_job() -> Job:
    return Job.model_validate_json((EX / "job.backend.json").read_text())


# ── skill matching ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,want,not_want", [
    ("Strong in MySQL", {"MySQL"}, {"SQL"}),
    ("JavaScript and React.", {"JavaScript", "React"}, {"Java"}),
    ("We use C++ and C#", {"C++", "C#"}, set()),
    ("Let's go ahead with next steps", set(), {"Go", "Next.js"}),
    ("Services in Go, frontend in Next", {"Go", "Next.js"}, set()),
    ("Please express your ideas", set(), {"Express"}),  # sentence-initial "Express" is a known false positive
    ("ReactJS, Node.js, k8s", {"React", "Node.js", "Kubernetes"}, set()),
    ("GitHub Actions for CI, code on GitHub", {"CI/CD", "Git"}, set()),
    ("React Native and Tailwind CSS", {"React Native", "Tailwind CSS"}, {"React", "CSS"}),
])
def test_find(text, want, not_want):
    found = set(default().find(text))
    assert want <= found
    assert not (not_want & found)


def test_canonical():
    tax = default()
    assert tax.canonical("reactjs") == "React"
    assert tax.canonical("Tailwind") == "Tailwind CSS"
    assert tax.canonical("Underwater basket weaving") is None


# ── job analysis ─────────────────────────────────────────────────────────────

def test_weights_and_preferred(fe_job):
    p = analyze(fe_job)
    assert p.role == "frontend"
    assert p.weight("React") >= 3.0            # in the title
    assert p.weight("Next.js") > p.weight("GraphQL")
    assert "GraphQL" in p.preferred and "Figma" in p.preferred
    assert "TypeScript" not in p.preferred


def test_inline_plus_is_preferred(be_job):
    p = analyze(be_job)
    assert p.role == "backend"
    assert {"Kafka", "Microservices", "AWS"} <= p.preferred
    assert "Redis" not in p.preferred


@pytest.mark.parametrize("title,role", [
    ("Full Stack Developer (MERN)", "fullstack"),
    ("SDE 2 - Frontend", "frontend"),
    ("Android Developer", "mobile"),
    ("Software Engineer", "fullstack"),   # no signal, no skills -> broad default
])
def test_role_from_title(title, role):
    assert analyze(Job(title=title)).role == role


def test_role_from_skills_when_title_silent():
    j = Job(title="Software Engineer", description="Requirements\nReact, TypeScript, CSS, Redux, Jest")
    assert analyze(j).role == "frontend"


# ── tailoring ────────────────────────────────────────────────────────────────

def test_tailoring_raises_score_and_passes_guard(resume, fe_job, be_job):
    for job in (fe_job, be_job):
        res = tailor(resume, job)
        assert res.after.score > res.before.score
        assert check(resume, res.resume) == []


def test_frontend_picks_frontend_framing(resume, fe_job):
    r = tailor(resume, fe_job).resume
    assert r.headlines[0].roles == ["frontend"]
    first = r.experience[0].bullets
    assert any("React + TypeScript onboarding" in b.text for b in first)
    assert r.skills[0].name == "Frontend"


def test_backend_picks_backend_framing(resume, be_job):
    r = tailor(resume, be_job).resume
    assert "Redis" in " ".join(b.text for b in r.experience[0].bullets)
    assert r.headlines[0].roles == ["backend"]


def test_roles_stay_chronological_and_projects_capped(resume, fe_job):
    r = tailor(resume, fe_job, max_projects=2).resume
    assert [e.company for e in r.experience] == [e.company for e in resume.experience]
    assert len(r.projects) == 2


def test_never_adds_undeclared_skill(resume, be_job):
    # Kafka is wanted but nowhere in the resume: it must stay missing.
    res = tailor(resume, be_job)
    assert "Kafka" in {m.skill for m in res.after.missing}
    assert "Kafka" not in json.dumps(res.resume.model_dump())


def test_lists_tagged_but_unprinted_skill(resume, fe_job):
    assert "Accessibility" not in [i for g in resume.skills for i in g.items]
    r = tailor(resume, fe_job).resume
    assert "Accessibility" in [i for g in r.skills for i in g.items]


def test_does_not_mutate_input(resume, fe_job):
    before = resume.model_dump()
    tailor(resume, fe_job)
    assert resume.model_dump() == before


# ── guard ────────────────────────────────────────────────────────────────────

def test_guard_catches_fabrication(resume, fe_job):
    r = tailor(resume, fe_job).resume
    r.experience[0].bullets[0].text = "Led a team of 20 building GraphQL services."
    r.skills[0].items.append("Kubernetes")
    r.experience[0].title = "Senior Software Engineer"
    v = check(resume, r)
    assert any("not written by you" in x for x in v)
    assert any("Kubernetes" in x for x in v)
    assert any("titles" in x for x in v)


def test_guard_rephrase_mode(resume, fe_job):
    r = tailor(resume, fe_job).resume
    r.experience[0].bullets[0].text = "Shipped a React onboarding flow for 40k+ monthly users."
    assert check(resume, r, allow_rephrase=True) == []
    r.experience[0].bullets[0].text = "Shipped a GraphQL onboarding flow for 40k+ monthly users."
    assert any("GraphQL" in x for x in check(resume, r, allow_rephrase=True))


# ── scoring & rendering ──────────────────────────────────────────────────────

def test_score_only_counts_printed_text(resume):
    job = Job(title="Developer", description="Requirements\nAccessibility")
    # Accessibility is only a tag in the original, so an ATS can't see it.
    assert score(resume, job).coverage == 0.0


def test_render(resume, fe_job):
    r = tailor(resume, fe_job).resume
    html, text = to_html(r), to_text(r)
    assert "<table" not in html and "<img" not in html
    for heading in ("SUMMARY", "SKILLS", "EXPERIENCE", "EDUCATION"):
        assert heading in text
    assert "Your Name" in html


def test_api(resume, fe_job):
    from fastapi.testclient import TestClient

    from resume_tailor.api import app

    c = TestClient(app)
    body = {"resume": resume.model_dump(), "job": fe_job.model_dump(), "options": {"html": True}}
    res = c.post("/tailor", json=body)
    assert res.status_code == 200
    data = res.json()
    assert data["after"]["score"] > data["before"]["score"]
    assert data["html"].startswith("<!DOCTYPE html>")
    assert c.post("/score", json={"resume": body["resume"], "job": body["job"]}).status_code == 200


def test_ui_endpoints(tmp_path, monkeypatch, resume, fe_job):
    from fastapi.testclient import TestClient

    import resume_tailor.api as api

    jd = {"id": "jd_x", "source": "t", "title": "React Dev", "company": "", "description": "React",
          "tags": [], "role": "frontend", "skills": {"React": 3.0}}
    (tmp_path / "jds.jsonl").write_text(json.dumps(jd) + "\n")
    monkeypatch.setattr(api, "DATASETS", tmp_path)
    c = TestClient(api.app)

    assert "<title>resume-tailor</title>" in c.get("/").text
    assert c.get("/api/example").json()["resume"]["basics"]["name"]
    assert c.get("/api/jobs?q=react").json()["total"] == 1
    assert c.get("/api/jobs/jd_x").json()["role"] == "frontend"
    assert c.get("/api/jobs/nope").status_code == 404
    assert c.get("/api/pipeline").json()["counts"]["jds"] == 1
    assert c.get("/api/pipeline/samples?kind=clean").json()["total"] == 0
    assert c.get("/api/pipeline/samples?kind=bogus").status_code == 400

    r = c.post("/tailor", json={"resume": resume.model_dump(), "job": fe_job.model_dump()}).json()
    first = r["diff"][0]["bullets"]
    assert any(b["changed"] and "React" in b["added_skills"] for b in first)
