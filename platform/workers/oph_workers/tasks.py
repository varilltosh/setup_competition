"""The one RQ entry point: run_job(job_id) loads the job row, runs the task for its kind, records the outcome.
Tasks are imported lazily so each container only needs the dependencies of its own queue."""
import os
import socket

from oph_common import db, events
from oph_common.events import JobContext, Cancelled, set_status


def _task(kind):
    if kind == "extract":
        from .task_extract import run_extract as f
    elif kind == "retarget":
        from .task_extract import run_retarget as f
    elif kind == "train":
        from .task_train import run_train as f
    elif kind == "export":
        from .task_train import run_export as f
    elif kind == "calibrate":
        from .task_train import run_calibrate as f
    elif kind == "mjlab_motion":
        from .task_train import run_mjlab_motion as f
    elif kind == "eval":
        from .task_eval import run_eval as f
    else:
        raise ValueError(f"unknown job kind {kind}")
    return f


def run_job(job_id):
    job = db.get_job(job_id)
    if job is None:
        return None
    if job["status"] in ("cancelled", "done"):
        return job["status"]
    try:
        if events.r().exists(f"oph:job:{job_id}:cancel"):
            set_status(job_id, "cancelled")
            return "cancelled"
    except Exception:
        pass
    ctx = JobContext(job_id)
    set_status(job_id, "running", worker=os.environ.get("OPH_WORKER_NAME", socket.gethostname()), error=None,
               traceback=None)
    ctx.log(f"=== {job['kind']} job {job_id} (attempt {job.get('attempts', 0) + 1}) on {socket.gethostname()}")
    try:
        result = _task(job["kind"])(ctx, job)
        ctx.progress(100, "done")
        set_status(job_id, "done", result=result, progress=100)
        return "done"
    except Cancelled:
        ctx.log("job cancelled")
        set_status(job_id, "cancelled")
        return "cancelled"
    except Exception as e:
        tb = events.format_exc()
        ctx.log(tb)
        set_status(job_id, "failed", error=f"{type(e).__name__}: {e}", traceback=tb)
        return "failed"
    finally:
        ctx.close()
