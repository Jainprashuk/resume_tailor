from resume_tailor.pipeline.quality import backwards_claim, clean_title, new_terms
from resume_tailor.pipeline.validate import validate


def test_clean_title_extracts_role():
    assert clean_title("We’re Hiring | UI Developer") == "UI Developer"
    assert clean_title("Hiring Alert | Associate Software Engineer - Cyber (Peraton)") == "Associate Software Engineer"
    assert clean_title("WE’RE HIRING: REACT, NODE.JS & SQL DEVELOPER INTERN! 🚀") == "React, Node.js & SQL Developer Intern"
    assert clean_title("We are looking for an experienced ML Engineer to join our team!") == "ML Engineer"
    assert clean_title("Senior Front-End Developer – II — Gurgaon") == "Senior Front-End Developer"


def test_clean_title_rejects_non_job_posts():
    assert clean_title("🚀 I built HireGenie AI — an autonomous AI recruitment platform") is None
    assert clean_title("As businesses increasingly rely on data & quantitative decision-making") is None
    assert clean_title("A Step Forward in My Software Engineering Journey") is None
    assert clean_title("🚀We’re Hiring!") is None


def test_new_terms():
    assert new_terms("Implemented role-based access controls.", "Implemented role-based access controls on AWS IAM.") == ["IAM"]
    assert new_terms("Built state management for dashboard.", "Built Redux-based state management for React dashboard.") == []
    assert new_terms("Encrypted data in real-time database.", "Encrypted data in Firebase Realtime database.") == []


def test_validate_rejects_invented_names():
    task = {"job_title": "Python AWS Engineer", "wanted": ["AWS"],
            "bullets": [{"text": "Implemented role-based access controls, cutting incidents by 75%.", "may_mention": ["AWS"]}]}
    reasons = validate(task, ["Implemented role-based access controls on AWS IAM, cutting incidents by 75%."])
    assert any("not in the original" in r for r in reasons)
    assert not validate(task, ["Implemented role-based access controls on AWS, cutting incidents by 75%."])


def test_backwards_claim():
    assert backwards_claim("Built a dashboard, increasing load time by 30%.")
    assert backwards_claim("Refactored the API, reducing throughput by 20%.")
    assert not backwards_claim("Cut load time by 30% and reduced bugs by 45%.")
    assert not backwards_claim("Increased incident detection speed by 75%.")
    assert not backwards_claim("Reduced test coverage gaps by 40%.")
