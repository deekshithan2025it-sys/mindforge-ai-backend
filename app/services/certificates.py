"""Certificate eligibility and the overall grade, calculated from a journey's stored scores.

This is the single source of truth for grades. The frontend shows what this returns.

Marks (the same aggregation the app has always used):
  * each lesson: MCQ out of 5 + tasks out of 10 = 15
  * final assessment: MCQ out of 20 + tasks out of 30 = 50
  * maximum = number of lessons x 15 + 50, so it follows the real number of lessons
  * a missing score counts as 0 earned; its marks still count towards the maximum

A certificate is issued for a certified journey once every lesson is completed and both parts of
the final assessment are recorded, with an overall percentage of at least 50%.

The grade is chosen from the exact fraction earned / maximum. Comparisons use whole numbers
(earned x 100 against threshold x maximum), so nothing is rounded before the grade is decided.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

LESSON_MCQ_MAX = 5
LESSON_TASK_MAX = 10
LESSON_MAX = LESSON_MCQ_MAX + LESSON_TASK_MAX
FINAL_MCQ_MAX = 20
FINAL_TASK_MAX = 30
FINAL_MAX = FINAL_MCQ_MAX + FINAL_TASK_MAX

# (minimum percentage, grade), highest first. A percentage below the last entry earns no certificate.
GRADE_SCALE: tuple[tuple[int, str], ...] = (
    (95, "O"),  # Outstanding
    (90, "A+"),
    (80, "A"),
    (70, "B"),
    (60, "C"),
    (50, "D"),
)
CERTIFICATE_THRESHOLD = GRADE_SCALE[-1][0]
BELOW_THRESHOLD = "Below Certificate Threshold"


class _StepScores(Protocol):
    status: str
    mcq_score: int | None
    task_score: int | None


class _JourneyScores(Protocol):
    certified: bool
    final_score: int | None
    final_task_score: int | None
    steps: Iterable[_StepScores]


@dataclass(frozen=True)
class CertificateResult:
    earned: int
    maximum: int
    percentage: float  # exact, for display only; never used to decide the grade
    completed: bool
    eligible: bool
    grade: str | None  # O (Outstanding), A+, A, B, C or D when eligible, otherwise None


def grade_for(earned: int, maximum: int) -> str:
    """The grade for a score, or BELOW_THRESHOLD. Uses exact integer comparisons."""
    if maximum <= 0:
        return BELOW_THRESHOLD
    for minimum, grade in GRADE_SCALE:
        if earned * 100 >= minimum * maximum:
            return grade
    return BELOW_THRESHOLD


def certificate_for(journey: _JourneyScores) -> CertificateResult:
    steps = list(journey.steps)
    lessons_earned = sum((s.mcq_score or 0) + (s.task_score or 0) for s in steps)
    final_earned = (journey.final_score or 0) + (journey.final_task_score or 0)
    earned = lessons_earned + final_earned
    maximum = len(steps) * LESSON_MAX + FINAL_MAX

    final_recorded = journey.final_score is not None and journey.final_task_score is not None
    completed = bool(steps) and all(s.status == "completed" for s in steps) and final_recorded
    grade = grade_for(earned, maximum)
    eligible = bool(journey.certified) and completed and grade != BELOW_THRESHOLD
    return CertificateResult(
        earned=earned,
        maximum=maximum,
        percentage=(earned * 100 / maximum) if maximum else 0.0,
        completed=completed,
        eligible=eligible,
        grade=grade if eligible else None,
    )
