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
    created_at TEXT NOT NULL,
    proposal_id INTEGER REFERENCES decisions(id),
    review_scope TEXT CHECK(review_scope IN ('queue', 'outside_queue')),
    notes TEXT NOT NULL DEFAULT '' CHECK(length(notes) <= 100)
);
CREATE INDEX IF NOT EXISTS decisions_by_event ON decisions(event_id, id DESC);
CREATE TABLE IF NOT EXISTS batch_snapshots (
    batch_id TEXT PRIMARY KEY REFERENCES jobs(id),
    payload TEXT NOT NULL
);
"""

REVIEW_ACTIONS = ("confirm", "escalate", "propose")
ROLE_ACTIONS = {
    "Reviewer": {"pending": REVIEW_ACTIONS, "reject": REVIEW_ACTIONS, "escalate": ("propose",)},
    "Approver": {"propose": ("approve", "reject", "adjust")},
}
APPROVAL_CONFIRMATION = "The ticket text matches the proposed intent"
CORRECTION_REASONS = ("Apply correct intent category", "Use a more specific intent")
DECISION_REASONS = {
    "confirm": ("Predicted intent fits the ticket", "Ticket matches routing guidance"),
    "escalate": ("Potential priority issue", "Needs a specialist", "More information is needed"),
    "propose": CORRECTION_REASONS,
    "approve": (APPROVAL_CONFIRMATION,),
    "reject": ("Current route fits the ticket", "Insufficient evidence for the proposal", "More information is needed"),
    "adjust": CORRECTION_REASONS,
}
NOTES_LIMIT = 100


def available_actions(role, status):
    return ROLE_ACTIONS.get(role, {}).get(status, ())


def intent_options(predicted_label, proposal_label=None):
    return [label for label in range(77) if label not in (predicted_label, proposal_label)]


def same_operator(actor, proposed_by):
    return actor.strip().casefold() == proposed_by.strip().casefold()


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        with self.transaction() as db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(decisions)")}
            if "proposal_id" not in columns:
                db.execute("ALTER TABLE decisions ADD COLUMN proposal_id INTEGER REFERENCES decisions(id)")
                db.execute("""UPDATE decisions AS approval SET proposal_id=(
                    SELECT max(proposal.id) FROM decisions AS proposal
                    WHERE proposal.event_id=approval.event_id AND proposal.action='propose'
                        AND proposal.id < approval.id
                    ) WHERE approval.action IN ('approve','reject')""")
            if "review_scope" not in columns:
                db.execute("""ALTER TABLE decisions ADD COLUMN review_scope TEXT
                    CHECK(review_scope IN ('queue', 'outside_queue'))""")
            if "notes" not in columns:
                db.execute("ALTER TABLE decisions ADD COLUMN notes TEXT NOT NULL DEFAULT '' CHECK(length(notes) <= 100)")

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

    def finish(self, job_id, result, tickets=(), snapshot=None):
        if snapshot is not None:
            tickets = list(tickets)
            queued = snapshot["queue"]
            selected = {entry["event_id"] for entry in queued}
            if (len(selected) != len(queued) or len(queued) != snapshot["slots"]
                    or not selected <= {ticket["event_id"] for ticket in tickets}
                    or [entry["queue_position"] for entry in queued] != list(range(1, len(queued) + 1))):
                raise ValueError("The queue snapshot does not match its batch or budget.")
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
            if snapshot is not None:
                db.execute("INSERT INTO batch_snapshots VALUES (?, ?)", (job_id, json.dumps(snapshot)))

    def batch_snapshot(self, batch_id):
        rows = self.read("SELECT payload FROM batch_snapshots WHERE batch_id=?", (batch_id,))
        return json.loads(rows[0]["payload"]) if rows else None

    def pending_approvals(self):
        return self.read("""SELECT tickets.*, decisions.id AS proposal_id, decisions.created_at,
                   decisions.actor AS proposal_actor
            FROM tickets JOIN decisions ON decisions.event_id=tickets.event_id
            WHERE decisions.action='propose' AND decisions.id=(
                SELECT max(id) FROM decisions WHERE event_id=tickets.event_id
            ) ORDER BY decisions.id""")

    def fail(self, job_id, error):
        with self.transaction() as db:
            db.execute(
                "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=? AND status IN ('queued','running')",
                (str(error)[-1000:], timestamp(), job_id),
            )

    def decisions(self, event_id=None):
        where = "WHERE decisions.event_id=?" if event_id else ""
        return self.read(
            f"""SELECT decisions.*, tickets.batch_id, tickets.message_id, tickets.model_version,
                       tickets.predicted_label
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

    def record(self, event_id, action, actor, reason, corrected_label=None, proposal_id=None, *, role, notes=""):
        actor = actor.strip()
        if not actor:
            raise ValueError("Enter a demo operator name.")
        if len(notes) > NOTES_LIMIT:
            raise ValueError(f"Notes must be {NOTES_LIMIT} characters or fewer.")
        with self.transaction() as db:
            ticket = db.execute("SELECT * FROM tickets WHERE event_id=?", (event_id,)).fetchone()
            if not ticket:
                raise ValueError("Only tickets from a completed demo replay can be reviewed.")
            latest = db.execute("SELECT * FROM decisions WHERE event_id=? ORDER BY id DESC LIMIT 1",
                                (event_id,)).fetchone()
            current = latest["action"] if latest else "pending"
            if action not in available_actions(role, current):
                raise ValueError("This ticket changed or the action is unavailable for your role.")
            if reason not in DECISION_REASONS[action]:
                if action == "approve":
                    raise ValueError("Confirm that the ticket text matches the proposed intent.")
                raise ValueError("Select a reason for this decision.")
            if current == "propose":
                if proposal_id != latest["id"]:
                    raise ValueError("The proposal changed. Refresh the ticket before deciding.")
                if same_operator(actor, latest["actor"]):
                    raise ValueError("Use a different demo identity to decide on a proposed correction.")
            else:
                proposal_id = None
            if action in {"propose", "adjust"}:
                proposed_label = latest["corrected_label"] if action == "adjust" else None
                if corrected_label not in intent_options(ticket["predicted_label"], proposed_label):
                    raise ValueError("Select a different intent for the correction.")
            else:
                corrected_label = latest["corrected_label"] if current == "propose" else None
            review_scope = None
            batch = db.execute("SELECT payload FROM batch_snapshots WHERE batch_id=?", (ticket["batch_id"],)).fetchone()
            if batch:
                queue = json.loads(batch["payload"])["queue"]
                review_scope = "queue" if any(row["event_id"] == event_id for row in queue) else "outside_queue"
            db.execute(
                """INSERT INTO decisions (event_id, action, actor, reason, corrected_label, created_at,
                   proposal_id, review_scope, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                # An adjustment supersedes the proposal and remains in the approval queue.
                (event_id, "propose" if action == "adjust" else action, actor, reason, corrected_label,
                 timestamp(), proposal_id, review_scope, notes.strip()),
            )

    def approved(self):
        return self.read(
            """SELECT decisions.id AS approval_id, decisions.proposal_id, decisions.event_id,
                      decisions.corrected_label AS label, tickets.message_id, tickets.batch_id
               FROM decisions JOIN tickets USING (event_id)
               WHERE decisions.action='approve' AND decisions.id=(
                   SELECT max(id) FROM decisions WHERE event_id=tickets.event_id
               ) ORDER BY decisions.id""",
        )
