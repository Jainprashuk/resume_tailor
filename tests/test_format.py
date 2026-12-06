"""Rebuilding a resume in its own format: field clean-up, style, rendering."""
import io

import pdfplumber
import pytest

from resume_tailor.parse import fix_experience, fix_project, not_captured, role_format
from resume_tailor.pipeline.validate import validate
from resume_tailor.render import to_html, to_pdf
from resume_tailor.schema import Bullet, Experience, Project, Resume, Section, Style
from resume_tailor.style import extract_style, section_key

LINES = ["StrideOne — B2B Fintech Lending NBFC, Gurugram, India",
         "Software Engineer, StrideOne | Jul 2025 – Present",
         "BugTrace (Error Observability Platform, Python/FastAPI) — 2025",
         "Stack: Python (FastAPI), Node.js, MongoDB | Live Demo: bugtrace.example.in"]
WANT = {"title": "Software Engineer", "company": "StrideOne", "start": "Jul 2025", "end": "Present",
        "company_line": "StrideOne — B2B Fintech Lending NBFC, Gurugram, India"}


@pytest.mark.parametrize("raw", [   # every arrangement the model actually produced
    {"company": "StrideOne — B2B Fintech Lending NBFC, Gurugram, India", "title": "Software Engineer, StrideOne | Jul 2025 – Present"},
    {"title": "Software Engineer, StrideOne", "company": "Jul 2025 – Present", "start": "StrideOne — B2B Fintech Lending NBFC, Gurugram, India"},
    {"title": "Software Engineer, StrideOne | Jul 2025 – Present", "company": "StrideOne", "start": "Jul 2025", "end": "Present",
     "company_line": "StrideOne — B2B Fintech Lending NBFC, Gurugram, India"},
])
def test_fix_experience_puts_fields_back(raw):
    got = fix_experience(raw, LINES)
    assert {k: got[k] for k in WANT} == WANT


def test_fix_experience_leaves_normal_roles_alone():
    got = fix_experience({"title": "Backend Developer", "company": "Acme", "start": "2021 - 2023", "end": ""}, LINES)
    assert (got["title"], got["company"], got["start"], got["end"]) == ("Backend Developer", "Acme", "2021", "2023")


@pytest.mark.parametrize("raw", [
    {"name": "BugTrace (Error Observability Platform, Python/FastAPI)", "subtitle": " — 2025",
     "meta": "Stack: Python (FastAPI), Node.js, MongoDB | Live Demo:"},
    {"name": "BugTrace (Error Observability Platform, Python/FastAPI)", "subtitle": "Error Observability Platform, Python/FastAPI",
     "date": "2025", "meta": "Stack: Python (FastAPI), Node.js, MongoDB | Live Demo:"},
])
def test_fix_project_splits_name_subtitle_date_and_takes_meta_verbatim(raw):
    got = fix_project(raw, LINES)
    assert (got["name"], got["subtitle"], got["date"]) == ("BugTrace", "Error Observability Platform, Python/FastAPI", "2025")
    assert got["meta"] == LINES[3]          # the full line from the PDF, link included


def test_role_format_read_from_the_pdf():
    r = Resume.model_validate({"basics": {"name": "X"}, "experience": [{"company": "StrideOne", "title": "Software Engineer"}]})
    assert role_format(r, "\n".join(LINES)) == "{title}, {company}"


def test_section_keys():
    assert section_key("PROFESSIONAL EXPERIENCE") == "experience"
    assert section_key("Technical Skills") == "skills"
    assert section_key("Key Achievements") == "section:Key Achievements"
    assert section_key("Built a tool that finds recruiters") is None


def test_not_captured_reports_missing_lines():
    r = Resume.model_validate({"basics": {"name": "Asha"}, "experience": [
        {"company": "Acme", "title": "Engineer", "bullets": [{"text": "Built the onboarding flow for 40k users."}]}]})
    missed = not_captured(r, ["Asha", "Built the onboarding flow for 40k users.", "Volunteer teacher at Teach For India since 2019"])
    assert missed == ["Volunteer teacher at Teach For India since 2019"]


def test_validate_judges_only_what_the_model_adds():
    long_my = ("Partner cross-functionally with product and backend engineers to define API contracts up front, "
               "keeping post-release data issues on my features near zero across three product lines and two teams.")
    task = {"wanted": ["REST APIs"], "bullets": [{"text": long_my, "may_mention": ["REST APIs"]}]}
    assert not [x for x in validate(task, [long_my]) if "unchanged" not in x]       # already long, already says "my"
    assert any("first person" in x for x in validate(
        {"wanted": [], "bullets": [{"text": "Built the API.", "may_mention": []}]}, ["I built the API."]))


def _resume(style=None):
    return Resume(basics={"name": "Prashuk Jain", "email": "p@example.com", "location": "Gurugram", "links": ["github.com/x"]},
                  experience=[Experience(company="StrideOne", title="Software Engineer", start="Jul 2025", end="Present",
                                         org_line="StrideOne — B2B Fintech, Gurugram",
                                         bullets=[Bullet(text="Own the anchor management workflows."),
                                                  Bullet(text="Rebuilt the Top Customers module.")]),
                              Experience(company="StrideOne", title="Intern", start="Sep 2024", end="Jun 2025",
                                         org_line="StrideOne — B2B Fintech, Gurugram",
                                         bullets=[Bullet(text="Profiled and fixed frontend performance issues.")])],
                  projects=[Project(name="BugTrace", subtitle="Observability", date="2025", meta="Stack: FastAPI | Live Demo: x.in",
                                    bullets=[Bullet(text="Engineered the ingestion pipeline.")])],
                  sections=[Section(title="Key Achievements", items=["Co-authored a patent application."])],
                  style=style)


LATEX = Style(pages=1, page_width=612, page_height=792, font="lm", body_size=10, name_case="smallcaps",
              header_align="center", heading_upper=False, bullet="–", date_style="inline", date_sep=" | ",
              role_format="{title}, {company}",
              order=["summary", "skills", "experience", "projects", "section:Key Achievements", "education"],
              labels={"experience": "Experience", "projects": "Projects", "section:Key Achievements": "Key Achievements"})


def test_render_in_style_matches_the_original_layout():
    html = to_html(_resume(LATEX))
    assert html.count("— B2B Fintech, Gurugram") == 1                       # employer line once for both roles
    assert "<strong>Software Engineer, StrideOne</strong> | Jul 2025 – Present" in html
    assert "<strong>BugTrace</strong> (Observability) — 2025" in html
    assert html.index("Key Achievements") > html.index("Projects")         # original section order
    assert 'content: "–"' in html and "LMRomanCaps" in html


def test_pdf_text_reads_in_order_and_keeps_page_count():
    pdf = to_pdf(_resume(LATEX))
    with pdfplumber.open(io.BytesIO(pdf)) as d:
        text = d.pages[0].extract_text()
        assert len(d.pages) == 1 and round(float(d.pages[0].width)) == 612
    # ATS reading order: role line, then its bullets, then the next role.
    order = [text.index(s) for s in ("Software Engineer, StrideOne", "Own the anchor", "Rebuilt the Top", "Intern, StrideOne",
                                     "Profiled and fixed", "BugTrace", "Key Achievements", "Co-authored")]
    assert order == sorted(order)


def test_style_round_trip_from_a_rendered_pdf():
    st = extract_style(to_pdf(_resume(LATEX)))
    assert (st.page_width, st.font, st.bullet, st.date_style, st.header_align) == (612, "lm", "–", "inline", "center")
    assert st.name_case == "smallcaps" and st.heading_rule


def test_rewrite_that_drops_details_is_rejected_but_restructuring_is_fine():
    orig = ("Led end-to-end development of anchor management workflows, including onboarding pipelines, "
            "borrower-facility tracking, and analytics dashboards used by internal credit teams.")
    task = {"wanted": ["React"], "bullets": [{"text": orig, "may_mention": ["React"]}]}
    dropped = "Led end-to-end development of anchor management workflows using React, including onboarding pipelines."
    assert any("drops details" in x for x in validate(task, [dropped]))
    kept = orig.replace("workflows,", "workflows in React,")
    assert not validate(task, [kept])
    t2 = {"wanted": ["Python"], "bullets": [{"text": "Improved data pipeline reliability by 50% through implementing automated testing and validation.",
                                              "may_mention": ["Python"]}]}
    assert not validate(t2, ["Implemented automated testing and validation in Python, improving data pipeline reliability by 50%."])
