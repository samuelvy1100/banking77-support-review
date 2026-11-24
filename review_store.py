"""Transactional storage for demo review decisions and background job state."""
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK(kind IN ('replay', 'retrain')),
    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'failed')),
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prefect_id TEXT,
    params TEXT NOT NULL,
    result TEXT,
    error TEXT,
    finished_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_job_per_kind
    ON jobs(kind) WHERE status IN ('queued', 'running');
CREATE TABLE IF NOT EXISTS tickets (
    event_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES jobs(id),
    message_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_label INTEGER NOT NULL,
    UNIQUE (batch_id, message_id)
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES tickets(event_id),
    action TEXT NOT NULL CHECK(action IN ('confirm','escalate','propose','approve','reject')),
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    corrected_label INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_by_event ON decisions(event_id, id DESC);
"""

TRANSITIONS = {
    None: {"confirm", "escalate", "propose"},
    "escalate": {"propose"},
    "reject": {"confirm", "escalate", "propose"},
    "propose": {"approve", "reject"},
}


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def transaction(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def read(self, query, params=()):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(query, params)]

    def create_job(self, kind, actor, params=None):
        actor = actor.strip()
        if not actor:
            raise ValueError("Provide a demo operator name.")
        payload = json.dumps(params or {}, sort_keys=True)
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM jobs WHERE kind=? AND status IN ('queued','running')", (kind,)).fetchone():
                raise ValueError(f"A {kind} job is already running.")
            if kind == "retrain" and db.execute(
                "SELECT 1 FROM jobs WHERE kind='retrain' AND status='completed' AND params=?", (payload,),
            ).fetchone():
                raise ValueError("This correction set already produced a candidate.")
            job_id = uuid4().hex[:12]
            db.execute("INSERT INTO jobs (id, kind, status, actor, created_at, params) VALUES (?, ?, 'queued', ?, ?, ?)",
                       (job_id, kind, actor, timestamp(), payload))
        return job_id

    def jobs(self, kind=None):
        suffix = "WHERE kind=? " if kind else ""
        return self.read(f"SELECT * FROM jobs {suffix}ORDER BY rowid DESC", (kind,) if kind else ())

    def job(self, job_id):
        rows = self.read("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not rows:
            raise ValueError("Unknown job.")
        return rows[0]

    def start(self, job_id):
        with self.transaction() as db:
            changed = db.execute(
                "UPDATE jobs SET status='running' WHERE id=? AND status='queued'",
                (job_id,),
            ).rowcount
            if changed != 1:
                raise ValueError("Only a queued job can start.")

    def attach_prefect(self, job_id, prefect_id):
        with self.transaction() as db:
            db.execute("UPDATE jobs SET prefect_id=? WHERE id=? AND status='running'", (prefect_id, job_id))

    def finish(self, job_id, result, tickets=()):
        with self.transaction() as db:
            changed = db.execute(
                "UPDATE jobs SET status='completed', result=?, finished_at=? WHERE id=? AND status='running'",
                (json.dumps(result), timestamp(), job_id),
            ).rowcount
            if changed != 1:
                raise ValueError("Only a running job can publish results.")
            db.executemany(
                "INSERT INTO tickets VALUES (:event_id, :batch_id, :message_id, :model_version, :predicted_label)",
                tickets,
            )

    def fail(self, job_id, error):
        with self.transaction() as db:
            db.execute(
                "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=? AND status IN ('queued','running')",
                (str(error)[-1000:], timestamp(), job_id),
            )

    def decisions(self, event_id=None):
        where = "WHERE decisions.event_id=?" if event_id else ""
        return self.read(
            f"""SELECT decisions.*, tickets.batch_id, tickets.message_id, tickets.model_version
                FROM decisions JOIN tickets USING (event_id) {where}
                ORDER BY decisions.id DESC""",
            (event_id,) if event_id else (),
        )

    def batch_states(self, batch_id):
        return {row["event_id"]: row["action"] or "pending" for row in self.read(
            """SELECT tickets.event_id, decisions.action FROM tickets
               LEFT JOIN decisions ON decisions.id=(
                   SELECT max(id) FROM decisions WHERE event_id=tickets.event_id
               ) WHERE tickets.batch_id=?""", (batch_id,),
        )}

    def record(self, event_id, action, actor, reason, corrected_label=None):
        actor, reason = actor.strip(), reason.strip()
        if not actor or not reason:
            raise ValueError("Enter a name and a reason for this decision.")
        with self.transaction() as db:
            ticket = db.execute("SELECT * FROM tickets WHERE event_id=?", (event_id,)).fetchone()
            if not ticket:
                raise ValueError("Only tickets from a completed demo replay can be reviewed.")
            latest = db.execute("SELECT * FROM decisions WHERE event_id=? ORDER BY id DESC LIMIT 1",
                                (event_id,)).fetchone()
            current = latest["action"] if latest else None
            if action not in TRANSITIONS.get(current, set()):
                raise ValueError("This ticket changed or the requested action is unavailable.")
            if action == "propose":
                if corrected_label not in range(77) or corrected_label == ticket["predicted_label"]:
                    raise ValueError("Select an intent different from the predicted intent.")
            elif action in {"approve", "reject"}:
                if actor.casefold() == latest["actor"].casefold():
                    raise ValueError("Use a different demo identity to decide on a proposed correction.")
                corrected_label = latest["corrected_label"]
            else:
                corrected_label = None
            db.execute(
                "INSERT INTO decisions (event_id, action, actor, reason, corrected_label, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (event_id, action, actor, reason, corrected_label, timestamp()),
            )

    def approved(self):
        return self.read(
            """SELECT decisions.id AS approval_id, decisions.event_id, decisions.corrected_label AS label,
                      tickets.message_id
               FROM decisions JOIN tickets USING (event_id)
               WHERE decisions.action='approve' AND decisions.id=(
                   SELECT max(id) FROM decisions WHERE event_id=tickets.event_id
               ) ORDER BY decisions.id""",
        )
