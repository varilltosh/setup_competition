# syntax=docker/dockerfile:1.7
# Pipeline 3 worker: mjlab (mujoco-warp + rsl_rl, GPU) and SB3 (CPU MuJoCo) training, ONNX export, GPU info.
# CUDA 12.8 base = the CUDA build of the pinned torch 2.9.1 wheels (cu128). The CPU override
# (docker-compose.cpu.yml) builds the same image with TORCH_INDEX=cpu wheels (no CUDA libraries, ~5 GB smaller).
FROM python:3.11.13-slim-bookworm AS menagerie
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
ARG MENAGERIE_COMMIT=eea4c7431b63da8278b0ff31638e0b0e941cec0e
RUN git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie /opt/mujoco_menagerie \
 && cd /opt/mujoco_menagerie && git sparse-checkout set --no-cone /unitree_g1 /LICENSE && git checkout "$MENAGERIE_COMMIT" \
 && echo "$MENAGERIE_COMMIT" > COMMIT && rm -rf .git

FROM nvidia/cuda:12.8.1-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 MENAGERIE_DIR=/opt/mujoco_menagerie MJLAB_REPO=/opt/unitree_rl_mjlab \
    DATA_ROOT=/data PATH=/opt/venv/bin:$PATH NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev git \
      ca-certificates build-essential libegl1 libgl1 libgles2 libosmesa6 libglib2.0-0 curl tini \
 && rm -rf /var/lib/apt/lists/* \
 && userdel -r ubuntu 2>/dev/null; groupadd -g 1000 oph && useradd -m -u 1000 -g 1000 oph \
 && mkdir -p /data && chown oph:oph /data && python3.12 -m venv /opt/venv
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN pip install torch==2.9.1 torchvision==0.24.1 --index-url "$TORCH_INDEX"
# unitree_rl_mjlab: the mjlab task repo that trained E002 (eval/models/mjlab_g1/meta.json: "f954f6e add h2 and h2x robot").
# Its requirements/runtime.txt pins the whole runtime (mjlab 1.6.0, mujoco(-warp) 3.11.0, rsl-rl-lib 5.4.2, ...).
ARG MJLAB_COMMIT=f954f6e
RUN git clone https://github.com/unitreerobotics/unitree_rl_mjlab /opt/unitree_rl_mjlab \
 && cd /opt/unitree_rl_mjlab && git checkout "$MJLAB_COMMIT" && pip install -e . \
 && git log --oneline -1 > COMMIT
COPY docker/worker-train/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY --from=menagerie /opt/mujoco_menagerie /opt/mujoco_menagerie
COPY --chown=oph:oph oph /opt/oph
COPY --chown=oph:oph platform/common /opt/platform/common
COPY --chown=oph:oph platform/workers /opt/platform/workers
COPY --chown=oph:oph tests /opt/tests
ENV PYTHONPATH=/opt/oph:/opt/platform/common:/opt/platform/workers MJLAB_PYTHON=/opt/venv/bin/python \
    WARP_CACHE_PATH=/data/.cache/warp
WORKDIR /opt/oph
USER oph
ENTRYPOINT ["tini", "--"]
CMD ["python", "-m", "oph_workers.run", "train"]
