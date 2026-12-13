"""
Project / job metadata in SQLite on the data volume (WAL mode; every service opens it with a busy timeout, writes are
tiny and rare). Files (videos, motions, runs, reports) live in the project folders; the DB only indexes them.
"""
import os
import json
import time
import uuid
import sqlite3
import contextlib

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, created REAL NOT NULL, meta TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, project_id TEXT, kind TEXT NOT NULL, queue TEXT NOT NULL,
  status TEXT NOT NULL,              -- queued | running | done | failed | cancelled | interrupted
  params TEXT NOT NULL DEFAULT '{}', result TEXT, error TEXT, traceback TEXT,
  progress REAL DEFAULT 0, stage TEXT, worker TEXT, attempts INTEGER DEFAULT 0,
  created REAL NOT NULL, started REAL, finished REAL, heartbeat REAL
);
CREATE INDEX IF NOT EXISTS jobs_project ON jobs(project_id, created);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""
JSON_COLS = ("params", "result", "meta")
ACTIVE = ("queued", "running")


def new_id(n=12):
    return uuid.uuid4().hex[:n]


@contextlib.contextmanager
def connect():
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    con = sqlite3.connect(config.DB_PATH, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    try:
        yield con
    finally:
        con.close()


def init():
    with connect() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)


def _row(r):
    if r is None:
        return None
    d = dict(r)
    for k in JSON_COLS:
        if k in d and d[k] is not None:
            try:
                d[k] = json.loads(d[k])
            except (TypeError, ValueError):
                pass
    return d


# ---------------- projects
def create_project(name, meta=None):
    pid = new_id(10)
    with connect() as con:
        con.execute("INSERT INTO projects(id, name, created, meta) VALUES (?,?,?,?)",
                    (pid, name, time.time(), json.dumps(meta or {})))
    return get_project(pid)


def get_project(pid):
    with connect() as con:
        return _row(con.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone())


def list_projects():
    with connect() as con:
        return [_row(r) for r in con.execute("SELECT * FROM projects ORDER BY created DESC")]


def update_project(pid, **fields):
    if "meta" in fields:
        fields["meta"] = json.dumps(fields["meta"])
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as con:
        con.execute(f"UPDATE projects SET {sets} WHERE id=?", (*fields.values(), pid))


def delete_project(pid):
    with connect() as con:
        con.execute("DELETE FROM jobs WHERE project_id=?", (pid,))
        con.execute("DELETE FROM projects WHERE id=?", (pid,))


# ---------------- jobs
def create_job(kind, project_id, params, job_id=None):
    jid = job_id or new_id()
    with connect() as con:
        con.execute("INSERT INTO jobs(id, project_id, kind, queue, status, params, created) VALUES (?,?,?,?,?,?,?)",
                    (jid, project_id, kind, config.queue_for(kind, params), "queued", json.dumps(params), time.time()))
    return get_job(jid)


def get_job(jid):
    with connect() as con:
        return _row(con.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())


def update_job(jid, **fields):
    for k in ("params", "result"):
        if k in fields and not isinstance(fields[k], str) and fields[k] is not None:
            fields[k] = json.dumps(fields[k], default=str)
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as con:
        con.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), jid))


def list_jobs(project_id=None, status=None, kind=None, queue=None, limit=200):
    q, args = "SELECT * FROM jobs WHERE 1=1", []
    for col, val in (("project_id", project_id), ("kind", kind), ("queue", queue)):
        if val:
            q += f" AND {col}=?"
            args.append(val)
    if status:
        st = status if isinstance(status, (list, tuple)) else [status]
        q += f" AND status IN ({','.join('?' * len(st))})"
        args += list(st)
    q += " ORDER BY created DESC LIMIT ?"
    args.append(limit)
    with connect() as con:
        return [_row(r) for r in con.execute(q, args)]
