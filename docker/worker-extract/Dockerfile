# syntax=docker/dockerfile:1.7
# Pipeline 1 worker: ffmpeg (imageio-ffmpeg static binary) + MediaPipe + MuJoCo retargeting + headless preview.
# ---- shared stages (identical in every Python image -> layers are built once and shared on disk)
FROM python:3.11.13-slim-bookworm AS menagerie
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
ARG MENAGERIE_COMMIT=eea4c7431b63da8278b0ff31638e0b0e941cec0e
RUN git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie /opt/mujoco_menagerie \
 && cd /opt/mujoco_menagerie && git sparse-checkout set --no-cone /unitree_g1 /LICENSE && git checkout "$MENAGERIE_COMMIT" \
 && echo "$MENAGERIE_COMMIT" > COMMIT && rm -rf .git

FROM python:3.11.13-slim-bookworm AS pybase
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MENAGERIE_DIR=/opt/mujoco_menagerie DATA_ROOT=/data
# libEGL/GLES (NVIDIA EGL via the container toolkit "graphics" capability) + OSMesa (CPU fallback) for mujoco.Renderer
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libosmesa6 libglib2.0-0 \
      curl tini && rm -rf /var/lib/apt/lists/* \
 && groupadd -g 1000 oph && useradd -m -u 1000 -g 1000 oph && mkdir -p /data && chown oph:oph /data
COPY --from=menagerie /opt/mujoco_menagerie /opt/mujoco_menagerie

# ---- service
FROM pybase
COPY docker/worker-extract/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
 && python -c "import mediapipe as mp; [mp.solutions.pose.Pose(model_complexity=c).close() for c in (0, 1, 2)]"
COPY --chown=oph:oph oph /opt/oph
COPY --chown=oph:oph platform/common /opt/platform/common
COPY --chown=oph:oph platform/workers /opt/platform/workers
COPY --chown=oph:oph tests /opt/tests
ENV PYTHONPATH=/opt/oph:/opt/platform/common:/opt/platform/workers
WORKDIR /opt/oph
USER oph
ENTRYPOINT ["tini", "--"]
CMD ["python", "-m", "oph_workers.run", "extract"]
