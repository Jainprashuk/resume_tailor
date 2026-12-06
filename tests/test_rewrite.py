import json

from resume_tailor.rewrite import rewrite
from resume_tailor.schema import Bullet, Experience, Job, Resume


def _resume(bullets):
    return Resume.model_validate({
        "basics": {"name": "Test Person", "email": "t@example.com"},
        "experience": [Experience(company="Acme", title="Engineer", start="2023", end="Present",
                                  bullets=bullets).model_dump()],
    })


JOB = Job(title="Backend Developer", company="X",
          description="We want Python, AWS and PostgreSQL experience. Docker is a plus.")
BULLETS = [
    Bullet(text="Automated data ingestion with scripts, improving reliability by 90%.", tags=["Python"]),
    Bullet(text="Led a team of 4 engineers to cut query latency by 25%.", tags=["PostgreSQL"]),
    Bullet(text="Mentored 2 interns on code review practices."),
]


def fake(replies):
    calls = []

    def gen(system, user):
        calls.append(json.loads(user))
        return json.dumps({"bullets": replies})
    gen.calls = calls
    return gen


def test_good_rewrite_is_kept_and_passes_guard():
    r = _resume(BULLETS)
    gen = fake(["Automated data ingestion with Python scripts, improving reliability by 90%.",
                "Led a team of 4 engineers to cut PostgreSQL query latency by 25%.",
                "Mentored 2 interns on code review practices."])
    res = rewrite(r, r, JOB, generate=gen)
    assert res.error is None
    assert res.rewritten == 2 and res.rejected == 0
    texts = [b.text for b in res.resume.experience[0].bullets]
    assert "Python scripts" in texts[0] and "PostgreSQL query" in texts[1]
    assert res.resume.experience[0].bullets[0].tags == ["Python"]   # tags survive


def test_bullet_that_drops_a_number_falls_back_others_stay():
    r = _resume(BULLETS)
    gen = fake(["Automated data ingestion with Python scripts, improving reliability by 90%.",
                "Led engineers to cut PostgreSQL query latency by 25%.",       # lost "4"
                "Mentored 2 interns on code review practices."])
    res = rewrite(r, r, JOB, generate=gen)
    texts = [b.text for b in res.resume.experience[0].bullets]
    assert texts[1] == BULLETS[1].text
    assert "Python scripts" in texts[0]
    assert res.outcomes[("Acme", 1)].status == "rejected"
    assert any("numbers" in x for x in res.outcomes[("Acme", 1)].reasons)
    assert res.outcomes[("Acme", 1)].attempt.startswith("Led engineers")


def test_invented_skill_is_rejected():
    r = _resume(BULLETS)
    gen = fake(["Automated data ingestion with Python and Kafka, improving reliability by 90%.",
                BULLETS[1].text, BULLETS[2].text])
    res = rewrite(r, r, JOB, generate=gen)
    assert res.resume.experience[0].bullets[0].text == BULLETS[0].text
    assert res.rejected == 1


def test_garbage_reply_keeps_tier0():
    r = _resume(BULLETS)
    res = rewrite(r, r, JOB, generate=lambda s, u: "sorry, I can't")
    assert [b.text for b in res.resume.experience[0].bullets] == [b.text for b in BULLETS]
    assert res.error is None and res.rewritten == 0


def test_model_down_returns_tier0_with_error():
    r = _resume(BULLETS)

    def down(s, u):
        raise ConnectionError("refused")
    res = rewrite(r, r, JOB, generate=down)
    assert res.error and "refused" in res.error
    assert res.resume == r


def test_no_call_when_nothing_to_surface():
    r = _resume([Bullet(text="Mentored 2 interns on code review practices.")])
    gen = fake([])
    res = rewrite(r, r, JOB, generate=gen)
    assert gen.calls == [] and res.calls == 0
