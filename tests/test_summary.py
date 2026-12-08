import json

from resume_tailor.guard import check
from resume_tailor.pipeline.quality import naturalize, new_terms
from resume_tailor.pipeline.validate import revert_cosmetic
from resume_tailor.rewrite import rewrite, rewrite_summary, summary_task, validate_summary
from resume_tailor.schema import Job, Resume
from resume_tailor.skills import default

TAX = default()
SUMMARY = ("Full-Stack Software Engineer (2 years, React/Next.js + Django) building credit tooling that "
           "500 analysts rely on. Solid grounding in DSA, OOP, and system design from a CS degree.")
JOB = Job(title="Frontend Developer", company="X",
          description="Required: React, Redux, TypeScript, MongoDB, Web Performance.")


def _resume():
    return Resume.model_validate({
        "basics": {"name": "Test Person", "email": "t@example.com"},
        "summaries": [{"text": SUMMARY}],
        "experience": [{"company": "Acme", "title": "Engineer", "start": "2023", "end": "Present", "bullets": [
            {"text": "Rebuilt the supplier module as an interactive dashboard.", "tags": ["React", "Redux"]},
            {"text": "Fixed frontend performance issues, cutting load time from 4.2s to 1.6s."}]}],
        "projects": [{"name": "Side", "bullets": [{"text": "Stored events in MongoDB."}]}],
    })


def gen(*replies):
    calls = []

    def g(system, user):
        calls.append(user)
        return json.dumps({"insert": replies[min(len(calls), len(replies)) - 1]})
    g.calls = calls
    return g


def test_list_insertion_is_applied_and_keeps_every_word():
    out, n = rewrite_summary(_resume(), SUMMARY, JOB, gen([{"after": "React/Next.js", "text": ", Redux"}]), TAX)
    assert out.status == "rewritten" and n == 1
    assert "(2 years, React/Next.js, Redux + Django)" in out.after
    assert out.after.replace(", Redux", "") == SUMMARY


def test_model_sees_only_skills_it_may_add():
    g = gen([])
    rewrite_summary(_resume(), SUMMARY, JOB, g, TAX)
    can_add = json.loads(g.calls[0])["can_add"]
    assert "Redux" in can_add
    assert "MongoDB" not in can_add          # only in a side project, not years of work
    assert "TypeScript" not in can_add       # nowhere in the resume
    assert "Web Performance" not in can_add  # a practice, not a stack item


def test_bad_insertions_are_refused_and_summary_kept():
    bad = [
        [{"after": "React", "text": ", Redux"}],                       # splits "React/Next.js"
        [{"after": "React/Next.js", "text": ", MongoDB"}],             # not backed by work
        [{"after": "React/Next.js", "text": " with deep Redux expertise"}],   # prose, not a list
        [{"after": "system design", "text": ", Redux"}],               # education sentence / not a tech list
        [{"after": "not in the text", "text": ", Redux"}],
    ]
    for reply in bad:
        out, _ = rewrite_summary(_resume(), SUMMARY, JOB, gen(reply, reply), TAX)
        assert out.status == "rejected" and out.after == SUMMARY, reply


def test_retry_gets_the_reasons_and_can_succeed():
    g = gen([{"after": "React", "text": ", Redux"}], [{"after": "React/Next.js", "text": ", Redux"}])
    out, n = rewrite_summary(_resume(), SUMMARY, JOB, g, TAX)
    assert out.status == "rewritten" and n == 2
    assert "longer name" in g.calls[1]


def test_nothing_to_add_means_no_call():
    job = Job(title="Backend", company="Y", description="Required: Django.")
    g = gen([])
    out, n = rewrite_summary(_resume(), SUMMARY, job, g, TAX)
    assert out.status == "kept" and n == 0 and g.calls == []


def test_validate_summary_catches_free_rewrites():
    task = summary_task(_resume(), SUMMARY, JOB, TAX)
    swapped = SUMMARY.replace("Django", "Node.js")
    assert any("no longer names" in r for r in validate_summary(task, swapped, TAX))
    dropped = SUMMARY.replace(" DSA, OOP, and", "")
    assert any("drops details" in r for r in validate_summary(task, dropped, TAX))
    retitled = SUMMARY.replace("Full-Stack Software Engineer", "Frontend Developer")
    assert any("Titles stay" in r for r in validate_summary(task, retitled, TAX))


def test_rewrite_includes_summary_and_passes_guard():
    r = _resume()
    res = rewrite(r, r, JOB, generate=lambda s, u: json.dumps({"bullets": []}),
                  summary_generate=gen([{"after": "React/Next.js", "text": ", Redux"}]))
    assert res.summary.status == "rewritten"
    assert "Redux" in res.resume.summaries[0].text
    assert check(r, res.resume, allow_rephrase=True) == []


def test_naturalize_lowercases_pasted_concepts_only():
    assert naturalize("Built dashboards.", "Built dashboards, optimized for Web Performance.") == \
        "Built dashboards, optimized for web performance."
    assert naturalize("Led Accessibility audits.", "Led Accessibility audits in React.") == \
        "Led Accessibility audits in React."                       # the writer's own casing stays
    assert naturalize("x", "Accessibility work for React apps.") == "Accessibility work for React apps."
    task = {"bullets": [{"text": "Fixed slow pages for analysts.", "may_mention": ["Web Performance"]}],
            "wanted": ["Web Performance"]}
    assert revert_cosmetic(task, ["Fixed slow pages for analysts, improving Web Performance."]) == \
        ["Fixed slow pages for analysts, improving web performance."]


def test_slash_joined_skills_are_not_invented_names():
    assert new_terms("Engineer (React + Django) building tools.", "Engineer (Python/Django + React) building tools.") == []
    assert new_terms("Built tools.", "Built tools with Foo/Django.") == ["Foo"]
