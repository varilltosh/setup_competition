"""Enqueue a platform job on its RQ queue (used by the API and by worker crash recovery)."""
import time

from rq import Queue

from . import config


def enqueue(redis, job_id, queue):
    timeout = config.JOB_TIMEOUT_TRAIN_H * 3600 if queue == "train" else 6 * 3600
    Queue(queue, connection=redis).enqueue("oph_workers.tasks.run_job", job_id,
                                           job_id=f"oph-{job_id}-{int(time.time() * 1000)}",
                                           job_timeout=timeout, result_ttl=86400, failure_ttl=7 * 86400)
