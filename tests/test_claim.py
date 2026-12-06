import pytest
from fastapi.testclient import TestClient

from resume_tailor.api import app
from resume_tailor.ats import score
from resume_tailor.guard import check
from resume_tailor.schema import Job, Resume
from resume_tailor.tailor import claim, tailor

JOB = Job(title="Frontend Developer", company="X",
          description="Required: React, TypeScript, HTML, CSS. Nice to have: Bootstrap.")


def _resume(skills=True):
    return Resume.model_validate({
        "basics": {"name": "Test Person", "email": "t@example.com"},
        "skills": [{"name": "Frontend", "items": ["React", "TypeScript"]},
                   {"name": "Backend", "items": ["Django", "PostgreSQL"]}] if skills else [],
        "experience": [{"company": "Acme", "title": "Engineer", "start": "2023", "end": "Present",
                        "bullets": [{"text": "Built the borrower dashboard used by credit teams."},
                                    {"text": "Cut page load time by 40% with React code splitting."}]}],
    })


def missing(r):
    return {m.skill for m in score(r, JOB).missing}


def test_claim_on_bullet_tags_it_and_tailoring_lists_it():
    r0 = _resume()
    assert "CSS" in missing(tailor(r0, JOB).resume)
    r1, name = claim(r0, "css", [("experience", 0, 0)])
    assert name == "CSS"
    assert r1.experience[0].bullets[0].tags == ["CSS"]
    assert r0.experience[0].bullets[0].tags == []                  # input untouched
    res = tailor(r1, JOB)
    assert "CSS" not in missing(res.resume)
    assert "CSS" in res.resume.skills[0].items                      # lands with React/TypeScript
    assert check(r1, res.resume) == []
    assert res.after.score > tailor(r0, JOB).after.score


def test_claim_without_bullet_goes_to_the_skills_section():
    r1, _ = claim(_resume(), "HTML")
    assert "HTML" in r1.skills[0].items and "HTML" not in r1.skills[1].items
    r2, _ = claim(r1, "HTML")                                       # no duplicate
    assert r2.skills[0].items.count("HTML") == 1
    r3, _ = claim(_resume(skills=False), "HTML")
    assert [(g.name, g.items) for g in r3.skills] == [("Skills", ["HTML"])]


def test_claim_rejects_a_bullet_that_does_not_exist():
    with pytest.raises(ValueError):
        claim(_resume(), "CSS", [("experience", 0, 9)])


def test_claim_endpoint():
    c = TestClient(app)
    body = {"resume": _resume().model_dump(), "skill": "css",
            "places": [{"kind": "experience", "entry": 0, "bullet": 1}]}
    out = c.post("/api/claim", json=body).json()
    assert out["skill"] == "CSS"
    assert out["resume"]["experience"][0]["bullets"][1]["tags"] == ["CSS"]
    assert c.post("/api/claim", json={**body, "places": [{"kind": "project", "entry": 0, "bullet": 0}]}).status_code == 422
