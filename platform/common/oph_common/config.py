"""Platform settings, all from environment variables (see .env.example for the meaning of each)."""
import os


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


DATA_ROOT = os.environ.get("DATA_ROOT", "/data")
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
DB_PATH = os.environ.get("OPH_DB", os.path.join(DATA_ROOT, "platform.db"))
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 2048)
UPLOAD_CHUNK_MB = _int("UPLOAD_CHUNK_MB", 16)
OPH_ROOT = os.environ.get("OPH_ROOT", "/opt/oph")
S3_BUCKET = os.environ.get("S3_BUCKET", "")
S3_PREFIX = os.environ.get("S3_PREFIX", "oph")
EVAL_WORKERS = _int("EVAL_WORKERS", 0)          # 0 = all CPU cores
TRAIN_GPU = os.environ.get("TRAIN_GPU_DEVICE", "0")
JOB_TIMEOUT_TRAIN_H = _int("JOB_TIMEOUT_TRAIN_H", 72)
AUTO_RESUME = os.environ.get("AUTO_RESUME", "1") == "1"
GPU_TARGET_PERCENT = _int("GPU_TARGET_PERCENT", 70)   # "fill the GPU" mode of a training job: total VRAM in use after sizing

QUEUES = ("extract", "extract_gvhmr", "train", "eval")
# job kind -> queue
KIND_QUEUE = dict(extract="extract", retarget="extract", train="train", export="train", calibrate="train",
                  mjlab_motion="train", eval="eval")
# extract jobs with a backend listed here go to that backend's own worker (a separate image with its own GPU stack)
BACKEND_QUEUE = dict(gvhmr_gmr="extract_gvhmr")


def queue_for(kind, params=None):
    if kind == "extract" and params:
        return BACKEND_QUEUE.get(params.get("backend"), KIND_QUEUE[kind])
    return KIND_QUEUE[kind]
