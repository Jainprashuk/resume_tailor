"""Tailor a structured resume to a job, ATS-friendly and without inventing anything."""

from .ats import score
from .guard import check
from .schema import Job, Resume
from .tailor import tailor

__all__ = ["Job", "Resume", "check", "score", "tailor"]
