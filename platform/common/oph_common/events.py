"""
Live job events over Redis (logs, progress, metrics, status), plus durable copies on the data volume so a browser
that reconnects later (or after a restart) still gets the full history.

Channel  oph:job:<id>          pub/sub, JSON messages {"type": "log"|"progress"|"metric"|"status", ...}
List     oph:job:<id>:tail     last 500 log lines (fast replay for the UI)
Files    /data/jobs/<id>/log.txt, metrics.jsonl
Key      oph:job:<id>:cancel   set by the API; jobs poll it (JobContext.cancelled)
Channel  oph:events            global job status changes (Jobs page)
"""
import os
import json
import time
import traceback

import redis

from . import config, db

TAIL = 500
_redis = None


def r():
    global _redis
    if _redis is None:
        _redis = redis.Redis.from_url(config.REDIS_URL, decode_responses=True)
    return _redis


def job_dir(jid):
    d = os.path.join(config.DATA_ROOT, "jobs", jid)
    os.makedirs(d, exist_ok=True)
    return d


def publish(jid, msg):
    msg = dict(msg, job=jid, ts=time.time())
    try:
        r().publish(f"oph:job:{jid}", json.dumps(msg, default=str))
    except redis.RedisError:
        pass          # logs still go to the file; the UI falls back to polling


def publish_global(msg):
    try:
        r().publish("oph:events", json.dumps(dict(msg, ts=time.time()), default=str))
    except redis.RedisError:
        pass


class Cancelled(Exception):
    pass


class JobContext:
    """Handed to every task: log(), progress(), metric(), cancelled(), heartbeat()."""

    def __init__(self, jid):
        self.id = jid
        self.dir = job_dir(jid)
        self._log = open(os.path.join(self.dir, "log.txt"), "a", buffering=1)
        self._metrics = open(os.path.join(self.dir, "metrics.jsonl"), "a", buffering=1)
        self._last_progress = 0.0
        self._last_db = 0.0
        self._last_cancel_check = 0.0
        self._cancel = False

    def log(self, *parts):
        line = " ".join(str(p) for p in parts)
        for ln in line.splitlines() or [""]:
            self._log.write(ln + "\n")
            try:
                p = r().pipeline()
                p.rpush(f"oph:job:{self.id}:tail", ln)
                p.ltrim(f"oph:job:{self.id}:tail", -TAIL, -1)
                p.expire(f"oph:job:{self.id}:tail", 7 * 86400)
                p.execute()
            except redis.RedisError:
                pass
            publish(self.id, dict(type="log", line=ln))

    def progress(self, pct, stage=None):
        pct = float(max(0.0, min(100.0, pct)))
        now = time.time()
        if now - self._last_progress < 0.5 and pct < 100:
            return
        self._last_progress = now
        publish(self.id, dict(type="progress", progress=pct, stage=stage))
        if now - self._last_db > 3 or pct >= 100:
            self._last_db = now
            db.update_job(self.id, progress=pct, stage=stage, heartbeat=now)

    def metric(self, values):
        rec = dict(values, ts=time.time())
        self._metrics.write(json.dumps(rec, default=float) + "\n")
        publish(self.id, dict(type="metric", values=rec))

    def heartbeat(self):
        db.update_job(self.id, heartbeat=time.time())

    def cancelled(self):
        now = time.time()
        if not self._cancel and now - self._last_cancel_check > 1.0:
            self._last_cancel_check = now
            try:
                self._cancel = bool(r().exists(f"oph:job:{self.id}:cancel"))
            except redis.RedisError:
                pass
        return self._cancel

    def check_cancel(self):
        if self.cancelled():
            raise Cancelled("cancelled by user")

    def close(self):
        self._log.close()
        self._metrics.close()


def set_status(jid, status, **fields):
    now = time.time()
    if status == "running":
        fields.setdefault("started", now)
    if status in ("done", "failed", "cancelled", "interrupted"):
        fields.setdefault("finished", now)
    db.update_job(jid, status=status, **fields)
    job = db.get_job(jid)
    publish(jid, dict(type="status", status=status, error=fields.get("error")))
    publish_global(dict(type="job", id=jid, status=status, kind=job["kind"] if job else None,
                        project_id=job["project_id"] if job else None))


def format_exc():
    return traceback.format_exc()
