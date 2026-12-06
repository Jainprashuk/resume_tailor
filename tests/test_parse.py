import pytest

from resume_tailor.parse import ParseError, build, extract_text

TEXT = """Asha Rao
asha@mail.test | Bengaluru
Frontend Developer
SUMMARY
Frontend developer with 3 years building React apps for fintech customers.
EXPERIENCE
Acme Pay | Software Engineer | Jan 2023 – Present
• Built the onboarding flow used by 40k+ users a month, cutting drop-
off by 18%.
• Led a team of 4 engineers to ship the new dashboard in React.
PROJECTS
Budget Bot
Tech Stack: Python, Telegram
• Wrote a bot that tracks spending for 300 users.
SKILLS
Languages: JavaScript, TypeScript, Python
Frameworks: React, Node.js
EDUCATION
B.Tech Computer Science, Example Institute, 2018 – 2022
"""


def data(**over):
    d = {
        "basics": {"name": "Asha Rao", "email": "asha@mail.test", "location": "Bengaluru"},
        "headline": "Frontend Developer",
        "summary": "Frontend developer with 3 years building React apps for fintech customers.",
        "experience": [{"company": "Acme Pay", "title": "Software Engineer", "start": "Jan 2023", "end": "Present",
                        "bullets": ["Built the onboarding flow used by 40k+ users a month, cutting drop-off by 18%.",
                                    "Led a team of 4 engineers to ship the new dashboard in React."]}],
        "projects": [{"name": "Budget Bot", "tech": ["Python"], "bullets": ["Wrote a bot that tracks spending for 300 users."]}],
        "skills": [{"name": "Languages", "items": ["JavaScript", "TypeScript", "Python"]},
                   {"name": "Frameworks", "items": ["React", "Node.js"]}],
        "education": [{"school": "Example Institute", "degree": "B.Tech Computer Science", "start": "2018", "end": "2022"}],
    }
    d.update(over)
    return d


def test_faithful_parse_is_kept_whole():
    r = build(data(), TEXT)
    assert not r.dropped and not r.flagged
    assert len(r.resume.experience[0].bullets) == 2          # wrapped, hyphenated bullet matched
    assert r.resume.projects[0].tags == ["Python"]
    assert r.resume.headlines[0].text == "Frontend Developer"
    assert "React" in r.declared


def test_invented_bullet_and_changed_number_are_dropped():
    d = data()
    d["experience"][0]["bullets"] = [
        "Built the onboarding flow used by 50k+ users a month, cutting drop-off by 18%.",   # 40k -> 50k
        "Architected a Kubernetes platform for 20 services.",                               # not in PDF
        "Led a team of 4 engineers to ship the new dashboard in React.",
    ]
    r = build(d, TEXT)
    assert [b.text for b in r.resume.experience[0].bullets] == ["Led a team of 4 engineers to ship the new dashboard in React."]
    assert len(r.dropped) == 2


def test_project_tech_borrowed_from_skills_is_dropped():
    d = data(projects=[{"name": "Budget Bot", "tech": ["Python", "React", "Node.js"],
                        "bullets": ["Wrote a bot that tracks spending for 300 users."]}])
    r = build(d, TEXT)
    assert r.resume.projects[0].tags == ["Python"]
    assert {x["text"] for x in r.dropped} == {"React", "Node.js"}


def test_skill_not_in_pdf_is_dropped_and_wrong_employer_flagged():
    d = data(skills=[{"name": "Languages", "items": ["JavaScript", "Rust"]}])
    d["experience"][0]["company"] = "Acme Payments Ltd"
    r = build(d, TEXT)
    assert r.resume.skills[0].items == ["JavaScript"]
    assert any("Acme Payments Ltd" in f for f in r.flagged)


def test_sentence_headline_becomes_summary():
    r = build(data(headline="Frontend developer with 3 years building React apps for fintech customers.", summary=""), TEXT)
    assert not r.resume.headlines and r.resume.summaries[0].text.startswith("Frontend developer")


def test_suggestions_come_from_the_same_entry():
    r = build(data(), TEXT)
    assert r.suggestions.get("experience.0.0") == ["React"]   # named in the other bullet of the same job


def test_non_pdf_and_scanned_pdf_are_errors():
    with pytest.raises(ParseError):
        extract_text(b"not a pdf")
