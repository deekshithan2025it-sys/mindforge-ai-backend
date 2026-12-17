"""Learning journeys, their steps, and the final assessments."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select

from ..deps import CurrentUser, DbSession
from ..models import Journey, Step, utcnow
from ..schemas import FinalMcqIn, FinalTaskIn, JourneyCreate, JourneyOut, StepOut, StepUpdate

router = APIRouter(prefix="/journeys", tags=["journeys"])


def _owned_journey(db: DbSession, user: CurrentUser, journey_id: str) -> Journey:
    journey = db.get(Journey, journey_id)
    if journey is None or journey.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Journey not found.")
    return journey


def _step(journey: Journey, number: int) -> Step:
    for step in journey.steps:
        if step.number == number:
            return step
    raise HTTPException(status_code=404, detail="Step not found.")


@router.get("", response_model=list[JourneyOut])
def list_journeys(user: CurrentUser, db: DbSession) -> list[JourneyOut]:
    rows = db.scalars(select(Journey).where(Journey.owner_id == user.id).order_by(Journey.created_at.desc())).all()
    return [JourneyOut.model_validate(row) for row in rows]


@router.post("", response_model=JourneyOut, status_code=status.HTTP_201_CREATED)
def create_journey(payload: JourneyCreate, user: CurrentUser, db: DbSession) -> JourneyOut:
    journey = Journey(
        owner_id=user.id,
        topic=payload.topic.strip(),
        description=payload.description,
        difficulty=payload.difficulty.strip(),
        bucket=payload.bucket,
        track=payload.track,
        task_format=payload.task_format,
        certified=payload.certified,
        language=payload.language,
        attempt=payload.attempt,
        previous_attempt_id=payload.previous_attempt_id,
    )
    for item in sorted(payload.steps, key=lambda step: step.number):
        journey.steps.append(
            Step(
                number=item.number,
                title=item.title.strip(),
                objective=item.objective,
                lesson=item.lesson,
                activity=item.activity,
                instructions=item.instructions,
                expected_output=item.expected_output,
                skills=item.skills,
                mcq=[question.model_dump(by_alias=True) for question in item.mcq],
                tasks=item.tasks,
            )
        )
    db.add(journey)
    db.commit()
    db.refresh(journey)
    return JourneyOut.model_validate(journey)


@router.get("/{journey_id}", response_model=JourneyOut)
def get_journey(journey_id: str, user: CurrentUser, db: DbSession) -> JourneyOut:
    return JourneyOut.model_validate(_owned_journey(db, user, journey_id))


@router.delete("/{journey_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_journey(journey_id: str, user: CurrentUser, db: DbSession) -> Response:
    db.delete(_owned_journey(db, user, journey_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch("/{journey_id}/steps/{number}", response_model=StepOut)
def update_step(journey_id: str, number: int, payload: StepUpdate, user: CurrentUser, db: DbSession) -> StepOut:
    step = _step(_owned_journey(db, user, journey_id), number)

    if payload.status is not None:
        step.status = payload.status
        if payload.status == "completed":
            step.completed_at = step.completed_at or utcnow()
        else:
            step.completed_at = None
    if payload.bookmarked is not None:
        step.bookmarked = payload.bookmarked
    if payload.notes is not None:
        step.notes = payload.notes
    if payload.summary is not None:
        step.summary = payload.summary
    if payload.chat is not None:
        step.chat = [message.model_dump(by_alias=True, exclude_none=True) for message in payload.chat]
    if payload.mcq_status is not None:
        step.mcq_status = payload.mcq_status
    if payload.mcq_score is not None:
        step.mcq_score = payload.mcq_score
        step.mcq_attempts += 1
        if payload.mcq_status is None:
            step.mcq_status = "completed"
    if payload.task_notes is not None:
        step.task_notes = payload.task_notes
    if payload.task_feedback is not None:
        step.task_feedback = payload.task_feedback
    if payload.task_score is not None:
        step.task_score = payload.task_score
        step.task_attempts += 1

    db.commit()
    db.refresh(step)
    return StepOut.model_validate(step)


@router.post("/{journey_id}/close", response_model=JourneyOut)
def close_journey(journey_id: str, user: CurrentUser, db: DbSession) -> JourneyOut:
    # Closing is one-way and idempotent: a second call keeps the original closed_at.
    journey = _owned_journey(db, user, journey_id)
    if not journey.closed:
        journey.closed = True
        journey.closed_at = utcnow()
        db.commit()
        db.refresh(journey)
    return JourneyOut.model_validate(journey)


@router.post("/{journey_id}/final-mcq", response_model=JourneyOut)
def record_final_mcq(journey_id: str, payload: FinalMcqIn, user: CurrentUser, db: DbSession) -> JourneyOut:
    journey = _owned_journey(db, user, journey_id)
    journey.final_score = payload.score
    journey.final_mcq_attempts += 1
    db.commit()
    db.refresh(journey)
    return JourneyOut.model_validate(journey)


@router.post("/{journey_id}/final-task", response_model=JourneyOut)
def record_final_task(journey_id: str, payload: FinalTaskIn, user: CurrentUser, db: DbSession) -> JourneyOut:
    journey = _owned_journey(db, user, journey_id)
    journey.final_task_score = payload.score
    journey.final_task_notes = payload.notes
    journey.final_task_feedback = payload.feedback
    journey.final_task_attempts += 1
    db.commit()
    db.refresh(journey)
    return JourneyOut.model_validate(journey)
