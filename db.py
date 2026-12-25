"""All storage: five small SQLite files, their backup, and optional pgvector search.

SQLite runs in WAL mode, so readers keep working while one writer is busy.
Every SQL value is passed as a parameter ("?"), never pasted into the SQL text.
"""

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

import config

# The one list of databases. Backup, restore and setup all use it, so none can be forgotten.
TABLES = {
    "documents.db": """
        CREATE TABLE documents (id INTEGER PRIMARY KEY, source TEXT NOT NULL, version TEXT NOT NULL,
            status TEXT NOT NULL, digest TEXT NOT NULL, content BLOB NOT NULL, UNIQUE (source, version));
        CREATE TABLE chunks (document_id INTEGER NOT NULL, position INTEGER NOT NULL,
            location TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY (document_id, position));
        CREATE TABLE document_events (id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL,
            action TEXT NOT NULL, actor TEXT NOT NULL, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);""",
    "tickets.db": """
        CREATE TABLE tickets (id INTEGER PRIMARY KEY, question TEXT NOT NULL, report TEXT NOT NULL,
            state TEXT NOT NULL, created_by TEXT NOT NULL);
        CREATE TABLE ticket_events (id INTEGER PRIMARY KEY, ticket_id INTEGER NOT NULL,
            state TEXT NOT NULL, actor TEXT NOT NULL, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);""",
    "vectors.db": """
        CREATE TABLE vectors (model TEXT NOT NULL, chunk_id TEXT NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY (model, chunk_id));""",
    "ai_runs.db": """
        CREATE TABLE ai_runs (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, actor TEXT NOT NULL,
            question TEXT NOT NULL, status TEXT NOT NULL, result TEXT NOT NULL,
            at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);""",
    "users.db": """
        CREATE TABLE users (name TEXT PRIMARY KEY, role TEXT NOT NULL, salt BLOB NOT NULL,
            password_hash BLOB NOT NULL);
        CREATE TABLE sessions (token_hash TEXT PRIMARY KEY, name TEXT NOT NULL, expires REAL NOT NULL);""",
}


# ---------------------------------------------------------------- opening, reading, writing


def turn_on_wal(connection: sqlite3.Connection) -> None:
    """Switch a new database to WAL mode. SQLite does not wait for a lock here, so we wait ourselves."""
    for _ in range(100):
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError:  # another thread or process is creating the same file
            time.sleep(0.05)
    raise sqlite3.OperationalError("The database stayed locked for 5 seconds")


def connect(name: str) -> sqlite3.Connection:
    """Open one database file and create its tables if the file is new."""
    config.LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.LOCAL_DIR / name, timeout=5, isolation_level=None)
    connection.row_factory = sqlite3.Row
    # Look before creating. V1 asked for the write lock here on every read, so a plain read
    # failed with "database is locked" while another request was writing.
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
        turn_on_wal(connection)
        connection.execute("BEGIN IMMEDIATE")
        # Look again: another process may have created the tables while we waited for the lock.
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
            for statement in TABLES[name].split(";"):
                connection.execute(statement)
        connection.execute("COMMIT")
    return connection


def read(name: str, sql: str, values: tuple = ()) -> list[dict]:
    """Run one SELECT and return the rows as plain dictionaries."""
    with closing(connect(name)) as connection:
        return [dict(row) for row in connection.execute(sql, values)]


@contextmanager
def writing(name: str) -> Iterator[sqlite3.Connection]:
    """Open a database for a change: either everything inside the "with" is saved, or nothing."""
    with closing(connect(name)) as connection:
        connection.execute("BEGIN IMMEDIATE")  # take the single write lock now, not half way through
        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")


# ---------------------------------------------------------------- backup and restore


def copy_database(source_file: Path, target_file: Path) -> None:
    """Copy one database safely, even while it is in use, and check the copy."""
    with closing(sqlite3.connect(source_file)) as source, closing(sqlite3.connect(target_file)) as target:
        source.backup(target)
        result = target.execute("PRAGMA integrity_check").fetchone()[0]
    if result != "ok":
        raise ValueError(f"{source_file.name} is damaged: {result}")


def copy_all(source_dir: Path, target_dir: Path) -> list[str]:
    """Copy every database that exists. Refuses to overwrite. Leaves nothing behind on failure."""
    names = [name for name in TABLES if (source_dir / name).is_file()]
    if not names:
        raise ValueError(f"No databases found in {source_dir}")
    for name in names:
        if (target_dir / name).exists():
            raise ValueError(f"{name} already exists in the target folder; choose an empty folder")
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name in names:
            copy_database(source_dir / name, target_dir / name)
    except (sqlite3.DatabaseError, ValueError):
        for name in names:
            (target_dir / name).unlink(missing_ok=True)
        raise
    return names


# ---------------------------------------------------------------- documents


def save_document(source: str, version: str, status: str, content: bytes, passages: list, actor: str) -> str:
    """Save one version of a file with its passages. A new CURRENT version replaces the old one."""
    digest = hashlib.sha256(content).hexdigest()
    with writing("documents.db") as connection:
        sql = "SELECT digest FROM documents WHERE source=? AND version=?"
        known = connection.execute(sql, (source, version)).fetchone()
        if known and known["digest"] == digest:
            return "duplicate"
        if known:
            raise ValueError("That version already exists with different content; use a new version name")
        if status == "CURRENT":
            replace_current(connection, source, actor)
        sql = "INSERT INTO documents (source, version, status, digest, content) VALUES (?, ?, ?, ?, ?)"
        document_id = connection.execute(sql, (source, version, status, digest, content)).lastrowid
        for position, (location, text) in enumerate(passages):
            connection.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)", (document_id, position, location, text))
        add_event(connection, document_id, "created as " + status, actor)
    return "added"


def replace_current(connection: sqlite3.Connection, source: str, actor: str) -> None:
    """Mark the current version of a file as OLD. Call this inside "writing"."""
    sql = "SELECT id FROM documents WHERE source=? AND status='CURRENT'"
    for row in connection.execute(sql, (source,)).fetchall():
        connection.execute("UPDATE documents SET status='OLD' WHERE id=?", (row["id"],))
        add_event(connection, row["id"], "replaced", actor)


def add_event(connection: sqlite3.Connection, document_id: int | None, action: str, actor: str) -> None:
    """Record who did what to a document, in the same transaction as the change."""
    sql = "INSERT INTO document_events (document_id, action, actor) VALUES (?, ?, ?)"
    connection.execute(sql, (document_id, action, actor))


def change_document(source: str, version: str, action: str, actor: str) -> str:
    """Hide a version ("delete") or make a hidden version current again ("restore")."""
    with writing("documents.db") as connection:
        sql = "SELECT id, status FROM documents WHERE source=? AND version=?"
        row = connection.execute(sql, (source, version)).fetchone()
        if not row or (row["status"] == "DELETED") != (action == "restore"):
            raise ValueError(f"Cannot {action} {source} {version}: no such version in that state")
        status = "DELETED"
        if action == "restore":
            # A file that called itself SUPERSEDED must not become current through delete and restore.
            sql = "SELECT action FROM document_events WHERE document_id=? ORDER BY id LIMIT 1"
            first_event = connection.execute(sql, (row["id"],)).fetchone()["action"]
            status = first_event.removeprefix("created as ")
        if status == "CURRENT":
            replace_current(connection, source, actor)
        connection.execute("UPDATE documents SET status=? WHERE id=?", (status, row["id"]))
        add_event(connection, row["id"], action + "d", actor)
    return status


# ---------------------------------------------------------------- incident tickets


def open_ticket(question: str, report: str, actor: str) -> dict:
    """Create a pending ticket. Asking again returns the open one instead of a second copy."""
    with writing("tickets.db") as connection:
        # Only an OPEN ticket is a duplicate. In V1 a rejected ticket blocked the question for ever.
        sql = "SELECT id, state FROM tickets WHERE question=? AND state IN ('pending', 'approved')"
        known = connection.execute(sql, (question,)).fetchone()
        if known:
            return {"id": known["id"], "state": known["state"], "duplicate": True}
        sql = "INSERT INTO tickets (question, report, state, created_by) VALUES (?, ?, 'pending', ?)"
        ticket_id = connection.execute(sql, (question, report, actor)).lastrowid
        sql = "INSERT INTO ticket_events (ticket_id, state, actor) VALUES (?, 'pending', ?)"
        connection.execute(sql, (ticket_id, actor))
    return {"id": ticket_id, "state": "pending", "duplicate": False}


def decide_ticket(ticket_id: int, decision: str, actor: str) -> dict:
    """Move a ticket one step. Nobody may decide on a ticket that they created."""
    needed = {"approved": "pending", "rejected": "pending", "completed": "approved"}[decision]
    with writing("tickets.db") as connection:
        sql = "SELECT state, created_by FROM tickets WHERE id=?"
        ticket = connection.execute(sql, (ticket_id,)).fetchone()
        if not ticket or ticket["state"] != needed:
            raise ValueError(f"Ticket {ticket_id} is not {needed}, so it cannot be {decision}")
        if ticket["created_by"] == actor:
            raise ValueError("A second person must decide on this ticket")
        connection.execute("UPDATE tickets SET state=? WHERE id=?", (decision, ticket_id))
        sql = "INSERT INTO ticket_events (ticket_id, state, actor) VALUES (?, ?, ?)"
        connection.execute(sql, (ticket_id, decision, actor))
    return {"id": ticket_id, "state": decision}


# ---------------------------------------------------------------- vectors and AI runs in SQLite


def load_vectors(model: str) -> dict:
    """All stored vectors of one exact model version, as {chunk id: numpy array}."""
    rows = read("vectors.db", "SELECT chunk_id, vector FROM vectors WHERE model=?", (model,))
    return {row["chunk_id"]: np.frombuffer(row["vector"], dtype=np.float32) for row in rows}


def save_vectors(model: str, vectors: dict) -> None:
    """Store new vectors as raw 4-byte numbers: a fifth of the size of V1's JSON text."""
    with writing("vectors.db") as connection:
        for chunk_id, vector in vectors.items():
            data = np.asarray(vector, dtype=np.float32).tobytes()
            connection.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", (model, chunk_id, data))


def clear_vectors(model: str) -> None:
    """Forget the vectors of one model only. V1 deleted every model's vectors."""
    with writing("vectors.db") as connection:
        connection.execute("DELETE FROM vectors WHERE model=?", (model,))


def save_run(kind: str, actor: str, result: dict) -> int:
    """Keep what the AI was asked and what it answered, including refused answers."""
    text = json.dumps(result, ensure_ascii=False)
    values = (kind, actor, result["question"], result["status"], text)
    with writing("ai_runs.db") as connection:
        sql = "INSERT INTO ai_runs (kind, actor, question, status, result) VALUES (?, ?, ?, ?, ?)"
        run_id = connection.execute(sql, values).lastrowid
    return run_id or 0


# ---------------------------------------------------------------- optional: vectors in PostgreSQL


def pg_connect():  # type: ignore[no-untyped-def]
    """Open PostgreSQL. The error message never contains the address or the password."""
    import psycopg  # imported here because PostgreSQL is optional

    try:
        return psycopg.connect(config.DATABASE_URL, connect_timeout=5)
    except psycopg.Error as error:
        raise ConnectionError("PostgreSQL is not reachable") from error


def pg_setup(dimensions: int) -> str:
    """Create the vector table and its HNSW index. Returns the table name."""
    if not 1 <= dimensions <= 2000:
        raise ValueError("A pgvector HNSW index allows at most 2,000 dimensions")
    # A table name cannot be a parameter. This one is safe: it contains only a checked integer.
    table = f"evidence_vectors_{int(dimensions)}"
    with pg_connect() as connection:
        connection.execute("SELECT pg_advisory_xact_lock(7001)")  # one creator at a time
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS {table} (model TEXT NOT NULL, chunk_id TEXT NOT NULL, "
            f"embedding vector({int(dimensions)}) NOT NULL, PRIMARY KEY (model, chunk_id))"
        )
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)"
        )
    return table


def pg_save_vectors(model: str, vectors: dict, dimensions: int) -> None:
    """Store the vectors that PostgreSQL does not have yet."""
    table = pg_setup(dimensions)
    rows = [(model, chunk_id, json.dumps([float(x) for x in vector])) for chunk_id, vector in vectors.items()]
    sql = f"INSERT INTO {table} VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING"  # noqa: S608  # nosec B608
    with pg_connect() as connection:
        connection.cursor().executemany(sql, rows)


def pg_search(model: str, question_vector: list, chunk_ids: list, limit: int, explain: bool = False) -> list:
    """The nearest chunks as (chunk_id, similarity). With explain=True: the query plan instead."""
    table = f"evidence_vectors_{len(question_vector)}"
    vector = json.dumps([float(x) for x in question_vector])
    # "<=>" is cosine distance. Only the chunks that are allowed right now may be returned.
    sql = (
        f"SELECT chunk_id, 1 - (embedding <=> %s::vector) FROM {table} "  # noqa: S608  # nosec B608
        "WHERE model=%s AND chunk_id = ANY(%s) ORDER BY embedding <=> %s::vector LIMIT %s"
    )
    if explain:
        sql = "EXPLAIN (ANALYZE, BUFFERS) " + sql
    with pg_connect() as connection:
        # The index looks at a fixed number of neighbours and filters afterwards. Without this
        # setting it can return too few rows. It is the default from pgvector 1.0.
        connection.execute("SET hnsw.iterative_scan = strict_order")
        return connection.execute(sql, (vector, model, chunk_ids, vector, limit)).fetchall()
