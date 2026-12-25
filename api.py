"""The web API and the dashboard. Start it with: python main.py serve

Every /v1 route needs a login. What each role may do:
    viewer    read, search and ask
    operator  also upload documents and prepare tickets
    approver  also decide on tickets, but never on their own
    admin     also create users
"""

import base64
import hashlib
import json
import logging
import re
import secrets
import sqlite3
import time
from collections.abc import Awaitable, Callable
from threading import BoundedSemaphore, Lock
from typing import Annotated, Literal

from fastapi import Body, Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import agent
import config
import db
import ingest
import llm
import search

app = FastAPI(
    title="EvidenceOps",
    version="2.0",
    docs_url="/docs" if config.DEV_MODE else None,
    redoc_url=None,
    openapi_url="/openapi.json" if config.DEV_MODE else None,
)
# Refuse unknown Host headers. Otherwise a web page could reach this local server (DNS rebinding).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.ALLOWED_HOSTS)
log = logging.getLogger("evidenceops")

# ---------------------------------------------------------------- limits, headers and errors

UPLOAD_LIMIT = 2_000_000
BODY_LIMIT = 20_000
COUNTS: dict = {"minute": 0, "seen": {}}
COUNTS_LOCK = Lock()


def too_many(key: str, limit: int) -> bool:
    """Count one event for this key. True if the key is over its limit for the current minute."""
    minute = int(time.time() // 60)
    with COUNTS_LOCK:
        if COUNTS["minute"] != minute:
            COUNTS["minute"] = minute
            COUNTS["seen"] = {}  # a new minute forgets everyone, so the table cannot grow for ever
        if key not in COUNTS["seen"] and len(COUNTS["seen"]) >= 10_000:
            key = "everyone else"
        COUNTS["seen"][key] = COUNTS["seen"].get(key, 0) + 1
        return COUNTS["seen"][key] > limit


def client_key(request: Request) -> str:
    """Who is calling, for the rate limit."""
    # Anyone can type an X-Forwarded-For header, and uvicorn may believe it. Unless we really are
    # behind a proxy, all requests with that header share one counter. In V1 it bypassed the limit.
    if "x-forwarded-for" in request.headers and not config.BEHIND_PROXY:
        return "forwarded"
    return request.client.host if request.client else "unknown"


def refuse_early(request: Request) -> JSONResponse | None:
    """Stop too many or too large requests before reading them."""
    if too_many("ip " + client_key(request), config.REQUESTS_PER_MINUTE):
        return JSONResponse({"detail": "Too many requests, wait a minute"}, 429)
    if request.method in ("GET", "HEAD"):
        return None
    # The web server never reads past Content-Length, so checking this number is enough.
    # V1 read the body here and stored it in Starlette's private request._body.
    size = request.headers.get("content-length", "")
    if not size.isdigit():
        return JSONResponse({"detail": "Content-Length is required"}, 411)
    limit = UPLOAD_LIMIT if request.url.path == "/v1/documents" else BODY_LIMIT
    if int(size) > limit:
        return JSONResponse({"detail": f"At most {limit} bytes are allowed"}, 413)
    return None


@app.middleware("http")
async def guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Runs around every request: limits first, then the route, then safe headers and one log line."""
    started = time.perf_counter()
    request_id = secrets.token_hex(8)
    response = refuse_early(request) or await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    line = {"id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "ms": round((time.perf_counter() - started) * 1000, 1)}  # fmt: skip
    log.info(json.dumps(line))  # never log questions, tokens or passwords
    return response


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """Say which field is wrong, but never send the value back: it could be a password."""
    problems = [{"field": ".".join(str(part) for part in item["loc"]), "problem": item["msg"]}
                for item in error.errors()]  # fmt: skip
    return JSONResponse({"detail": problems}, 422)


@app.exception_handler(ValueError)
def wrong_value(request: Request, error: ValueError) -> JSONResponse:
    """Our own checks raise ValueError with a message that is safe to show."""
    if type(error) is not ValueError:  # for example UnicodeEncodeError, whose text may hold data
        return JSONResponse({"detail": "The request contains invalid data"}, 400)
    return JSONResponse({"detail": str(error)}, 400)


@app.exception_handler(search.ModelError)
def model_problem(request: Request, error: search.ModelError) -> JSONResponse:
    """The model server is missing or failed."""
    return JSONResponse({"detail": f"AI is not available: {error}"}, 503)


@app.exception_handler(OSError)
@app.exception_handler(sqlite3.Error)
def storage_problem(request: Request, error: Exception) -> JSONResponse:
    """A file or database failed. The details may contain a folder path, so they go to the log only."""
    log.error("storage problem: %s", error)
    return JSONResponse({"detail": "A file or database is not available"}, 503)


# ---------------------------------------------------------------- users, passwords and sessions

RIGHTS = {
    "viewer": ("read",),
    "operator": ("read", "change"),
    "approver": ("read", "decide"),
    "admin": ("read", "manage"),
}


def hash_password(password: str, salt: bytes) -> bytes:
    """scrypt is slow on purpose and needs 32 MB, which makes guessing stolen hashes expensive."""
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=2**26)


def add_user(name: str, password: str, role: str) -> None:
    """Create a user, or change the password and role of an existing one and log them out."""
    if role not in RIGHTS or not re.fullmatch(r"[a-z0-9_-]{2,30}", name):
        raise ValueError("Use a short lowercase name and one of the roles: " + ", ".join(RIGHTS))
    if len(password) < 12:
        raise ValueError("The password needs at least 12 characters")
    salt = secrets.token_bytes(16)
    values = (name, role, salt, hash_password(password, salt))
    with db.writing("users.db") as connection:
        connection.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?, ?)", values)
        connection.execute("DELETE FROM sessions WHERE name=?", (name,))


def token_hash(token: str) -> str:
    """Only this hash is stored, so a stolen database contains no usable token."""
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(name: str, password: str) -> dict:
    """Check the password and return a new random token."""
    if too_many("login " + name, 5):  # counts every attempt, so a password cannot be guessed fast
        raise HTTPException(429, "Too many login attempts, wait a minute")
    rows = db.read("users.db", "SELECT * FROM users WHERE name=?", (name,))
    # Hash something even for an unknown name. Otherwise the fast reply reveals which names exist.
    salt = rows[0]["salt"] if rows else b"0" * 16
    expected = rows[0]["password_hash"] if rows else b""
    if not secrets.compare_digest(hash_password(password, salt), expected):
        raise HTTPException(401, "Wrong name or password")
    token = secrets.token_urlsafe(32)
    expires = time.time() + config.SESSION_HOURS * 3600
    with db.writing("users.db") as connection:
        connection.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        connection.execute("INSERT INTO sessions VALUES (?, ?, ?)", (token_hash(token), name, expires))
    return {"token": token, "name": name, "role": rows[0]["role"]}


Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


def current_user(credentials: Credentials) -> dict:
    """Find the user of this request. The role is read every time, so a change works at once."""
    if credentials:
        sql = """SELECT users.name, users.role FROM sessions JOIN users ON users.name = sessions.name
                 WHERE token_hash=? AND expires > ?"""
        rows = db.read("users.db", sql, (token_hash(credentials.credentials), time.time()))
        if rows:
            return rows[0]
    raise HTTPException(401, "Please log in")


User = Annotated[dict, Depends(current_user)]


def need(user: dict, right: str) -> None:
    """Stop the request if the user's role does not have this right."""
    if right not in RIGHTS[user["role"]]:
        raise HTTPException(403, f"The role {user['role']} may not do this")


# ---------------------------------------------------------------- what requests must look like

Method = Literal["keyword", "bm25", "vector", "hybrid", "rerank"]
Dataset = Literal["synthetic", "steel"]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]
TicketId = Annotated[int, Path(ge=1, le=2**62)]  # SQLite cannot store larger numbers


class Login(BaseModel):
    name: str = Field(max_length=30)
    password: str = Field(max_length=200)


class NewUser(Login):
    role: Literal["viewer", "operator", "approver", "admin"]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    method: Method = "hybrid"
    dataset: Dataset = "synthetic"
    history: bool = False


class AgentRequest(BaseModel):
    request: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    draft: bool = False


class DocumentChange(BaseModel):
    source: str = Field(max_length=60)
    version: str = Field(max_length=40)
    action: Literal["delete", "restore"]


class Decision(BaseModel):
    decision: Literal["approved", "rejected", "completed"]


# ---------------------------------------------------------------- routes: page, health, login


def content_hash(page: str, tag: str) -> str:
    """The browser runs our script only if it has this hash, so injected script is blocked."""
    start = page.index(f"<{tag}>") + len(tag) + 2
    inside = page[start : page.index(f"</{tag}>")]
    return "'sha256-" + base64.b64encode(hashlib.sha256(inside.encode()).digest()).decode() + "'"


@app.get("/", include_in_schema=False)
def dashboard() -> HTMLResponse:
    """The single-page dashboard with a strict content policy."""
    page = (config.ROOT / "dashboard.html").read_text(encoding="utf-8")
    policy = (
        f"default-src 'none'; connect-src 'self'; script-src {content_hash(page, 'script')}; "
        f"style-src {content_hash(page, 'style')}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    return HTMLResponse(page, headers={"Content-Security-Policy": policy})


@app.get("/health")
def health() -> dict:
    """For Docker: can we read the database? Shows nothing private."""
    db.read("users.db", "SELECT 1")
    return {"status": "ok"}


@app.post("/v1/login")
def login(body: Login) -> dict:
    """Exchange a name and password for a token that is valid for 8 hours."""
    return start_session(body.name, body.password)


@app.post("/v1/logout")
def logout(user: User, credentials: Credentials) -> dict:
    """End this session now."""
    if credentials:
        with db.writing("users.db") as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash(credentials.credentials),))
    return {"status": "logged out"}


@app.post("/v1/users")
def create_user(body: NewUser, user: User) -> dict:
    """Admins create users or reset passwords."""
    need(user, "manage")
    add_user(body.name, body.password, body.role)
    return {"name": body.name, "role": body.role}


# ---------------------------------------------------------------- routes: evidence


@app.get("/v1/overview")
def overview(user: User) -> dict:
    """Counts, and every problem found while reading the evidence files."""
    waiting = db.read("tickets.db", "SELECT count(*) AS n FROM tickets WHERE state='pending'")[0]["n"]
    return {"user": user, "passages": len(ingest.load_evidence()), "pending_tickets": waiting,
            "file_problems": ingest.read_starter_files()[1], "ai_enabled": config.AI_ENABLED}  # fmt: skip


@app.post("/v1/search")
def search_evidence(body: Question, user: User) -> dict:
    """Ranked passages, without an AI answer."""
    return search.search(ingest.load_evidence(body.dataset, body.history), body.question, body.method)


@app.get("/v1/documents")
def list_documents(user: User, limit: Limit = 20, offset: Offset = 0) -> dict:
    """Uploaded files, newest first."""
    sql = "SELECT source, version, status, digest FROM documents ORDER BY id DESC LIMIT ? OFFSET ?"
    return {"items": db.read("documents.db", sql, (limit, offset))}


@app.post("/v1/documents")
def upload_document(
    user: User, name: str, version: str, content: Annotated[bytes, Body(media_type="application/octet-stream")]
) -> dict:
    """Store one .txt or .pdf file. The file itself is the request body.

    This is a plain "def", so FastAPI runs it in a worker thread. V1 used "async def" here, and one
    slow PDF stopped the whole server.
    """
    need(user, "change")
    return ingest.save_upload(name, version, content, user["name"])


@app.post("/v1/documents/change")
def change_document(body: DocumentChange, user: User) -> dict:
    """Hide a version from search, or bring it back."""
    need(user, "change")
    return {"status": db.change_document(body.source, body.version, body.action, user["name"])}


@app.get("/v1/documents/file")
def download_document(user: User, source: str, version: str) -> Response:
    """The original bytes, exactly as uploaded."""
    sql = "SELECT content, digest FROM documents WHERE source=? AND version=? AND status != 'DELETED'"
    rows = db.read("documents.db", sql, (source, version))
    if not rows or hashlib.sha256(rows[0]["content"]).hexdigest() != rows[0]["digest"]:
        raise HTTPException(404, "No such file, or it was changed after the upload")
    headers = {"Content-Disposition": f'attachment; filename="{source}"'}
    return Response(rows[0]["content"], media_type="application/octet-stream", headers=headers)


@app.get("/v1/documents/events")
def document_events(user: User, source: str, version: str) -> dict:
    """Who uploaded, replaced, deleted or restored a version."""
    sql = """SELECT e.action, e.actor, e.at FROM document_events e JOIN documents d ON d.id = e.document_id
             WHERE d.source=? AND d.version=? ORDER BY e.id"""
    return {"items": db.read("documents.db", sql, (source, version))}


@app.get("/v1/report")
def report(user: User) -> dict:
    """Rejection rates and deployments, calculated in Python."""
    return {"report": ingest.investigation_report()}


@app.get("/v1/steel")
def steel(user: User) -> dict:
    """Mode B: counts from the real UCI dataset."""
    return ingest.steel_summary()


# ---------------------------------------------------------------- routes: AI

MODEL_SLOTS = BoundedSemaphore(2)  # one graphics card: more parallel answers only make all of them slow


def use_model(work: Callable[..., dict], *arguments: object) -> dict:
    """Run one long model job, or say "busy" at once instead of building a queue."""
    if not MODEL_SLOTS.acquire(blocking=False):
        raise HTTPException(503, "The model is busy, try again in a moment")
    try:
        return work(*arguments)
    finally:
        MODEL_SLOTS.release()


@app.get("/v1/models")
def models(user: User) -> dict:
    """The configured models and whether they are installed."""
    return llm.model_status()


@app.post("/v1/ask")
def ask(body: Question, user: User) -> dict:
    """An answer whose every claim was checked, or a refusal."""
    evidence = ingest.load_evidence(body.dataset, body.history)
    return use_model(llm.answer_question, body.question, evidence, body.method, user["name"])


@app.post("/v1/agent")
def investigate(body: AgentRequest, user: User) -> dict:
    """Run the bounded agent. Only operators may let it prepare a ticket."""
    if body.draft:
        need(user, "change")
    return use_model(agent.run_agent, body.request, user["name"], body.draft)


@app.get("/v1/runs")
def list_runs(user: User, limit: Limit = 20, offset: Offset = 0) -> dict:
    """Saved AI answers, including the refused ones."""
    sql = "SELECT id, kind, actor, question, status, at FROM ai_runs ORDER BY id DESC LIMIT ? OFFSET ?"
    return {"items": db.read("ai_runs.db", sql, (limit, offset))}


# ---------------------------------------------------------------- routes: tickets


@app.get("/v1/tickets")
def list_tickets(user: User, limit: Limit = 20, offset: Offset = 0) -> dict:
    """Incident tickets, newest first."""
    sql = "SELECT id, question, state, created_by FROM tickets ORDER BY id DESC LIMIT ? OFFSET ?"
    return {"items": db.read("tickets.db", sql, (limit, offset))}


@app.post("/v1/tickets")
def create_ticket(body: AgentRequest, user: User) -> dict:
    """Prepare a pending ticket without AI."""
    need(user, "change")
    return db.open_ticket(body.request, ingest.investigation_report(), user["name"])


@app.post("/v1/tickets/{ticket_id}/decision")
def decide(ticket_id: TicketId, body: Decision, user: User) -> dict:
    """A person approves, rejects or completes a ticket. No tool and no model can reach this."""
    need(user, "decide")
    try:
        return db.decide_ticket(ticket_id, body.decision, user["name"])
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.get("/v1/tickets/{ticket_id}")
def ticket_details(ticket_id: TicketId, user: User) -> dict:
    """One ticket with its report and its history."""
    rows = db.read("tickets.db", "SELECT * FROM tickets WHERE id=?", (ticket_id,))
    if not rows:
        raise HTTPException(404, "No such ticket")
    sql = "SELECT state, actor, at FROM ticket_events WHERE ticket_id=? ORDER BY id"
    return {**rows[0], "events": db.read("tickets.db", sql, (ticket_id,))}


@app.api_route("/api/{path:path}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
def old_api(path: str) -> JSONResponse:
    """Tell V1 clients what changed instead of a bare 404."""
    return JSONResponse({"detail": "The V1 API was removed. Use /v1 and log in with /v1/login"}, 410)
