"""Request and response shapes. JSON uses camelCase, so the frontend's data shape carries over."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, computed_field, model_validator
from pydantic.alias_generators import to_camel


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


UtcDateTime = Annotated[datetime, AfterValidator(_as_utc)]

Theme = Literal["dark", "light"]
Accent = Literal["en-US", "en-GB", "en-IN", "en-AU"]
StepStatus = Literal["pending", "in_progress", "completed"]
AssessStatus = Literal["not_attempted", "in_progress", "completed", "skipped"]
TaskFormat = Literal["code", "screenshot", "text"]
Bucket = Literal["skill", "subject", "object"]
# Languages a course can be taught in. Kept in step with COURSE_LANGUAGES in the frontend.
CourseLanguage = Literal["English", "Tamil", "Hindi", "Malayalam", "Telugu", "Kannada", "Bengali", "Marathi", "Gujarati"]
InterviewCategory = Literal["technical", "hr", "behavioral", "general"]
InterviewDifficulty = Literal["beginner", "intermediate", "advanced"]
InterviewRole = Literal["python", "java", "frontend", "backend", "fullstack", "aiml", "data"]
FontFamily = Literal["default", "serif", "palatino", "verdana", "trebuchet", "arial", "mono", "courier"]


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, from_attributes=True)


# ---- Accounts ----

class RegisterIn(CamelModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)
    name: str = Field(min_length=2, max_length=120)


class LoginIn(CamelModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class UserOut(CamelModel):
    email: str
    name: str
    country: str
    mobile: str
    dob: str
    gender: str
    active_seconds: int
    created_at: UtcDateTime


class ProfileIn(CamelModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    country: str | None = Field(default=None, max_length=80)
    mobile: str | None = Field(default=None, max_length=32)
    dob: str | None = Field(default=None, max_length=20)
    gender: str | None = Field(default=None, max_length=32)


class PasswordChangeIn(CamelModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=6, max_length=128)


class TokenOut(CamelModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class PreferencesModel(CamelModel):
    theme: Theme = "light"
    read_aloud: bool = True
    voice_search: bool = True
    large_text: bool = False
    read_aloud_accent: Accent = "en-US"
    interview_voice: bool = True
    language: str = Field(default="English", min_length=1, max_length=40)
    font_size: int = Field(default=16, ge=12, le=24)
    font_family: FontFamily = "default"


class ActivityIn(CamelModel):
    # Seconds of active use since the last save. The server adds them to the total.
    seconds: int = Field(ge=0, le=3600)


class ActivityOut(CamelModel):
    active_seconds: int


class AiMessageIn(CamelModel):
    role: Literal["user", "assistant"]
    # Plain text, or content blocks (text and base64 images) for marking screenshots.
    content: Annotated[str, Field(max_length=20000)] | Annotated[list[dict[str, Any]], Field(max_length=24)]


class AiMessagesIn(CamelModel):
    # Room for the teacher instructions, a full lesson and the notes about the learner.
    system: str = Field(default="", max_length=60000)
    messages: list[AiMessageIn] = Field(min_length=1, max_length=80)
    # 4000 covers the longest lesson generation the app asks for.
    max_tokens: int = Field(default=900, ge=1, le=8000)


class AiMessagesOut(CamelModel):
    text: str


class DecisionIn(CamelModel):
    # What the task is and what action is proposed, in plain text.
    state: str = Field(min_length=1, max_length=20000)
    # The questions the model should answer, with their instructions and criteria.
    questions: dict[str, Any] = Field(min_length=1)


class TranslateIn(CamelModel):
    language: str = Field(min_length=1, max_length=40)
    texts: list[Annotated[str, Field(max_length=5000)]] = Field(min_length=1, max_length=200)


class TranslateOut(CamelModel):
    translations: list[str]
    # Positions of texts that could not be translated this time (returned unchanged; ask again later).
    missing: list[int] = Field(default_factory=list)


RetrieveScope = Literal["journey", "course", "interview", "help"]


class RetrieveIn(CamelModel):
    query: str = Field(min_length=1, max_length=4000)
    scopes: list[RetrieveScope] = Field(min_length=1, max_length=4)
    # Limits "journey" to one of the learner's journeys, and ranks that lesson's passages a little higher.
    journey_id: str | None = Field(default=None, max_length=36)
    step: int | None = Field(default=None, ge=1, le=200)
    limit: int = Field(default=6, ge=1, le=12)


class SourceOut(CamelModel):
    id: str
    kind: str
    title: str
    text: str
    journey_id: str | None = None
    step: int | None = None
    score: float


class RetrieveOut(CamelModel):
    sources: list[SourceOut]
    method: str


class AiStatusOut(CamelModel):
    enabled: bool
    decision_enabled: bool = False
    # Whether the AI can read screenshots.
    vision_enabled: bool = False


class GradeIn(CamelModel):
    task_title: str = Field(min_length=1, max_length=1000)
    criteria: list[str] = Field(min_length=1, max_length=8)
    submission: str = Field(max_length=20000)
    format: Literal["text", "code"]
    # Output of the code when it was run. None means the code was not run.
    run_output: str | None = Field(default=None, max_length=5000)


class GradeOut(CamelModel):
    score: int
    criteria: list[bool]
    feedback: str


class MentorIn(CamelModel):
    question: str = Field(min_length=1, max_length=2000)
    lesson_title: str = Field(default="", max_length=300)
    # Passage id -> passage text. The model picks the id of the passage that best answers the question.
    passages: dict[str, Annotated[str, Field(min_length=1, max_length=1500)]] = Field(min_length=1, max_length=30)


class MentorOut(CamelModel):
    choice: str
    probability: float


class ContentOut(CamelModel):
    # Course content grouped for the app. Every field comes from the content_items table.
    ai_steps: list[dict[str, Any]]
    outlines: list[dict[str, Any]]
    generic_outline: list[dict[str, Any]]
    diagrams: dict[str, dict[str, Any]]
    py_problems: list[str]
    templates: dict[str, Any]
    classifier: dict[str, Any]


class QuestionOut(CamelModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: str
    category: str
    difficulty: str
    role: str | None
    text: str
    model_answer: str


# ---- Journeys ----

class McqItem(CamelModel):
    question: str = Field(min_length=1, max_length=1000)
    options: list[str] = Field(min_length=2, max_length=6)
    answer: int = Field(ge=0)
    explanation: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def answer_in_range(self) -> McqItem:
        if self.answer >= len(self.options):
            raise ValueError("answer must be the index of one of the options")
        return self


class SourceRefIn(CamelModel):
    n: int = Field(ge=1, le=99)
    title: str = Field(max_length=400)
    kind: str = Field(max_length=20)
    journey_id: str | None = Field(default=None, max_length=36)
    step: int | None = Field(default=None, ge=1, le=200)


class ChatMessage(CamelModel):
    role: Literal["user", "ai"]
    # Room for long answers with code and tables.
    text: str = Field(max_length=20000)
    diagram: str | None = Field(default=None, max_length=60)
    # The AI teacher's private notes about the learner, carried into its next answer.
    memory: str | None = Field(default=None, max_length=1500)
    # The sources (lesson passages and other course material) this answer cited.
    sources: list[SourceRefIn] | None = Field(default=None, max_length=12)


class StepIn(CamelModel):
    number: int = Field(ge=1, le=200)
    title: str = Field(min_length=1, max_length=300)
    objective: str = Field(default="", max_length=2000)
    lesson: dict[str, Any] = Field(default_factory=dict)
    activity: str = Field(default="", max_length=4000)
    instructions: list[str] = Field(default_factory=list, max_length=50)
    expected_output: str = Field(default="", max_length=2000)
    skills: list[str] = Field(default_factory=list, max_length=30)
    mcq: list[McqItem] = Field(default_factory=list, max_length=30)
    tasks: list[dict[str, Any]] | None = None


class StepOut(CamelModel):
    id: str
    number: int
    title: str
    objective: str
    lesson: dict[str, Any]
    activity: str
    instructions: list[str]
    expected_output: str
    skills: list[str]
    mcq: list[dict[str, Any]]
    tasks: list[dict[str, Any]] | None
    status: StepStatus
    completed_at: UtcDateTime | None
    bookmarked: bool
    notes: str
    mcq_status: AssessStatus
    mcq_score: int | None
    mcq_attempts: int
    task_notes: list[str]
    task_score: int | None
    task_feedback: list[str]
    task_attempts: int
    summary: str | None
    chat: list[dict[str, Any]]


class JourneyCreate(CamelModel):
    topic: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    difficulty: str = Field(min_length=1, max_length=40)
    bucket: Bucket | None = None
    track: str | None = Field(default=None, max_length=80)
    task_format: TaskFormat | None = None
    certified: bool = False
    language: CourseLanguage | None = None
    attempt: int = Field(default=1, ge=1, le=99)
    previous_attempt_id: str | None = Field(default=None, max_length=36)
    steps: list[StepIn] = Field(min_length=1, max_length=60)

    @model_validator(mode="after")
    def unique_step_numbers(self) -> JourneyCreate:
        numbers = [step.number for step in self.steps]
        if len(set(numbers)) != len(numbers):
            raise ValueError("step numbers must be unique")
        return self


class CertificateOut(CamelModel):
    earned: int
    maximum: int
    percentage: float
    completed: bool
    eligible: bool
    grade: str | None


class JourneyOut(CamelModel):
    id: str
    topic: str
    description: str
    difficulty: str
    bucket: Bucket | None
    track: str | None
    task_format: TaskFormat | None
    certified: bool
    language: str | None
    final_score: int | None
    final_task_score: int | None
    final_task_notes: list[str]
    final_task_feedback: list[str]
    final_mcq_attempts: int
    final_task_attempts: int
    attempt: int
    previous_attempt_id: str | None
    closed: bool
    closed_at: UtcDateTime | None
    created_at: UtcDateTime
    steps: list[StepOut]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def certificate(self) -> CertificateOut:
        """Eligibility and overall grade, calculated from the scores above (not stored)."""
        from .services.certificates import certificate_for

        r = certificate_for(self)
        return CertificateOut(
            earned=r.earned, maximum=r.maximum, percentage=r.percentage,
            completed=r.completed, eligible=r.eligible, grade=r.grade,
        )


class StepUpdate(CamelModel):
    """Only the fields sent are changed. A score also counts as one attempt."""
    status: StepStatus | None = None
    bookmarked: bool | None = None
    notes: str | None = Field(default=None, max_length=5000)
    summary: str | None = Field(default=None, max_length=5000)
    chat: list[ChatMessage] | None = Field(default=None, max_length=2000)
    mcq_status: AssessStatus | None = None
    mcq_score: int | None = Field(default=None, ge=0, le=5)
    task_notes: list[str] | None = Field(default=None, max_length=50)
    task_score: int | None = Field(default=None, ge=0, le=10)
    task_feedback: list[str] | None = Field(default=None, max_length=50)


class FinalMcqIn(CamelModel):
    score: int = Field(ge=0, le=20)


class FinalTaskIn(CamelModel):
    score: int = Field(ge=0, le=30)
    notes: list[str] = Field(default_factory=list, max_length=50)
    feedback: list[str] = Field(default_factory=list, max_length=50)


# ---- Reminders ----

class ReminderIn(CamelModel):
    title: str = Field(min_length=1, max_length=300)
    at: UtcDateTime


class ReminderOut(CamelModel):
    id: str
    title: str
    at: UtcDateTime


# ---- AI Mock Interview ----

class InterviewConfigIn(CamelModel):
    category: InterviewCategory
    category_label: str | None = Field(default=None, max_length=120)
    difficulty: InterviewDifficulty
    difficulty_label: str | None = Field(default=None, max_length=120)
    role: InterviewRole | None = None
    role_label: str | None = Field(default=None, max_length=120)
    count: int = Field(ge=1, le=15)
    notes: list[str] | None = Field(default=None, max_length=10)


class InterviewQuestionIn(CamelModel):
    # "model_answer" starts with Pydantic's reserved "model_" prefix, so allow it explicitly.
    model_config = ConfigDict(protected_namespaces=())

    id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=1000)
    category: InterviewCategory
    difficulty: InterviewDifficulty
    role: InterviewRole | None = None
    model_answer: str = Field(default="", max_length=4000)


class InterviewCreate(CamelModel):
    config: InterviewConfigIn
    questions: list[InterviewQuestionIn] = Field(min_length=1, max_length=15)

    @model_validator(mode="after")
    def check_questions(self) -> InterviewCreate:
        if len(self.questions) != self.config.count:
            raise ValueError("the number of questions must match the configured count")
        ids = [question.id for question in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError("question ids must be unique")
        return self


class AnswerIn(CamelModel):
    question_id: str = Field(min_length=1, max_length=120)
    text: str = Field(default="", max_length=10000)
    timed_out: bool = False


class ProgressIn(CamelModel):
    index: int = Field(ge=0, le=14)
    reviewing: bool = False


class InterviewPatch(CamelModel):
    """Saves progress. `answers` is the complete list of answers so far."""
    answers: list[AnswerIn] | None = Field(default=None, max_length=15)
    progress: ProgressIn | None = None


class QuestionEvaluationOut(CamelModel):
    relevance: int
    accuracy: int | None
    completeness: int
    clarity: int
    overall: int
    strengths: list[str]
    missing_concepts: list[str]
    suggestions: list[str]
    stronger_example: str
    # True when the answer does not address the question at all. Older records have no value.
    irrelevant: bool = False


class AnswerOut(CamelModel):
    question_id: str
    text: str
    timed_out: bool
    evaluation: QuestionEvaluationOut | None = None


class InterviewOut(CamelModel):
    id: str
    config: InterviewConfigIn
    questions: list[InterviewQuestionIn]
    answers: list[AnswerOut]
    progress: ProgressIn | None
    started_at: UtcDateTime
    completed_at: UtcDateTime | None
    abandoned_at: UtcDateTime | None
    overall: float | None
    evaluator: Literal["mock", "ai"]
