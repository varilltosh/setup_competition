"""
Worker entry point:  python -m oph_workers.run <queue>      (queue = extract | train | eval)

Uses RQ on Redis. Why RQ and not Celery: each worker listens to exactly one queue, jobs are plain function calls
with one argument (the job id; everything else is in SQLite), and RQ's fork-per-job "work horse" gives every job a
fresh process (MuJoCo/torch/CUDA state never leaks between jobs) with no broker/result-backend/routing setup.
Concurrency: one worker process per container -> one training job at a time per GPU.

On start-up the worker recovers jobs that were running when it (or the container) died: they are re-queued
(training resumes from the last checkpoint) up to MAX_ATTEMPTS times, otherwise marked "interrupted".
"""
import os
import sys
import time
import socket

from redis import Redis
from rq import Queue, Worker

from oph_common import config, db
from oph_common.jobqueue import enqueue
from oph_common.events import set_status

MAX_ATTEMPTS = 3


def recover(redis, queue, me):
    alive = {w.name for w in Worker.all(connection=redis) if w.name != me}
    for job in db.list_jobs(queue=queue, status="running", limit=1000):
        if job.get("worker") in alive:
            continue
        attempts = int(job.get("attempts") or 0) + 1
        if config.AUTO_RESUME and attempts <= MAX_ATTEMPTS:
            db.update_job(job["id"], attempts=attempts, status="queued")
            enqueue(redis, job["id"], queue)
            print(f"[recover] re-queued interrupted {job['kind']} job {job['id']} (attempt {attempts + 1})", flush=True)
        else:
            set_status(job["id"], "interrupted", error="worker restarted while the job was running")
            print(f"[recover] marked job {job['id']} interrupted", flush=True)


def main():
    queue = sys.argv[1] if len(sys.argv) > 1 else "extract"
    assert queue in config.QUEUES, queue
    os.makedirs(config.DATA_ROOT, exist_ok=True)
    db.init()
    redis = Redis.from_url(config.REDIS_URL)
    for _ in range(60):
        try:
            redis.ping()
            break
        except Exception:
            time.sleep(1)
    name = f"{queue}-{socket.gethostname()}"
    os.environ["OPH_WORKER_NAME"] = name
    for w in Worker.all(connection=redis):          # stale registration of this same container (restart)
        if w.name == name:
            try:
                w.register_death()
            except Exception:
                pass
    if queue == "train":
        from .sysinfo import start_publisher
        start_publisher("train")
    recover(redis, queue, name)
    Worker([Queue(queue, connection=redis)], connection=redis, name=name).work(with_scheduler=False)


if __name__ == "__main__":
    main()
