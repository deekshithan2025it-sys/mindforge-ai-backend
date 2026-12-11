# MindForge AI backend

FastAPI service for accounts, learning journeys, reminders and AI mock interviews.

- Python 3.11+ · FastAPI · SQLAlchemy 2 · Pydantic v2 · PyJWT
- PostgreSQL database (set with `DATABASE_URL`)
- Passwords are salted with scrypt. Access tokens are signed JWTs.
- JSON uses camelCase, matching the frontend data shape.
- Interview evaluation is a **mock**, labelled as such in the code.

## Set up PostgreSQL (once)

Install PostgreSQL 16 or newer, or run it in Docker:

```bash
docker run -d --name mindforge-pg -e POSTGRES_USER=mindforge -e POSTGRES_PASSWORD=mindforge -p 5432:5432 postgres:16
docker exec mindforge-pg psql -U mindforge -c "CREATE DATABASE mindforge_test;"
```

Without Docker, use `psql` as the `postgres` user to create the `mindforge` user (password `mindforge`) and the databases `mindforge` and `mindforge_test` owned by it.

## Run it

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env            # then set JWT_SECRET
uvicorn app.main:app --reload
```

- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Test it

```bash
pytest
```

## Endpoints (all under `/api/v1`, except `/health`)

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/auth/register` | Create an account, returns a token |
| POST | `/auth/login` | Sign in, returns a token |
| GET / PATCH | `/auth/me` | Read or update the profile |
| GET / PUT | `/auth/preferences` | Theme, read-aloud and interview voice settings |
| GET / POST | `/journeys` | List or create journeys with their steps |
| GET / DELETE | `/journeys/{id}` | Read or delete a journey |
| PATCH | `/journeys/{id}/steps/{number}` | Step status, bookmark, notes, chat, scores |
| POST | `/journeys/{id}/final-mcq` | Record the final MCQ score |
| POST | `/journeys/{id}/final-task` | Record the final task score and feedback |
| GET / POST | `/reminders` | List or create reminders |
| DELETE | `/reminders/{id}` | Delete a reminder |
| GET / POST | `/interviews` | List interviews, or start one (ends any unfinished one) |
| GET / PATCH | `/interviews/{id}` | Read, or save answers and progress |
| POST | `/interviews/{id}/submit` | Evaluate (mock) and complete the interview once |
| POST | `/interviews/{id}/abandon` | End an unfinished interview |

## Layout

```
app/
  main.py          app factory, CORS, routers, table creation
  config.py        settings from environment variables
  database.py      engine, sessions, base class
  models.py        database tables
  schemas.py       request and response shapes
  security.py      password hashing and tokens
  deps.py          database session and current-user dependencies
  routers/         one module per resource
  services/        evaluation (mock) and other logic without HTTP
tests/             pytest suite, run against the PostgreSQL database mindforge_test
```

## Not done yet

- **Migrations:** tables are created on startup. Add Alembic before the schema changes in production.
- **Rate limiting:** login is not rate-limited. Add it before public release.
- **Real AI evaluation and lesson generation:** `services/evaluation.py` is a placeholder. The lesson content still comes from the client.
- **Frontend:** the app still stores data in the browser. Pointing it at this API is a separate change.
- **Journey re-enrolment fields** (`attempt`, `closed`) are not modelled yet.
