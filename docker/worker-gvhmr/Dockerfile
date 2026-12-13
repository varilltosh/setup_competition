# syntax=docker/dockerfile:1.7
# Optional extract worker for the "gvhmr_gmr" backend (queue extract_gvhmr, compose profile "gvhmr", NVIDIA GPU only):
#   video -> GVHMR (world-grounded SMPL-X, zju3dv/GVHMR) -> GMR (SMPL-X -> Unitree G1, YanjieZe/GMR) -> motion_raw.npz
# Three Python environments, because the two upstream projects pin incompatible stacks:
#   /opt/venv-gvhmr  python 3.10, torch 2.3.0+cu121, numpy 1.23.5, pytorch3d 0.7.6   (GVHMR's requirements.txt)
#   /opt/venv-gmr    python 3.10, CPU torch, numpy 2, mujoco + mink                   (GMR's pyproject.toml)
#   system python    3.11, the platform worker (same packages as worker-extract)
# Package versions are the ones of the conda envs GVHMR/GMR were run with on the dev machine (constraints-*.txt).
#
# The model checkpoints and SMPL/SMPL-X body models are COPIED INTO THE IMAGE from the build context
# "gvhmr_checkpoints" (compose: GVHMR_CHECKPOINTS_DIR in .env), a folder laid out like GVHMR's inputs/checkpoints:
#   body_models/smpl/SMPL_{NEUTRAL,MALE,FEMALE}.pkl  body_models/smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz
#   gvhmr/gvhmr_siga24_release.ckpt  hmr2/epoch=10-step=25000.ckpt  vitpose/vitpose-h-multi-coco.pth  yolo/yolov8x.pt
# The finished image therefore runs on any machine with an NVIDIA GPU and needs no extra files.
# LICENCE: the SMPL/SMPL-X models may not be redistributed; keep this image in a private registry
# (or move it with docker save / docker load), never on a public one.

# ---- shared stages (identical to the other Python images -> shared layers)
FROM python:3.11.13-slim-bookworm AS menagerie
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
ARG MENAGERIE_COMMIT=eea4c7431b63da8278b0ff31638e0b0e941cec0e
RUN git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie /opt/mujoco_menagerie \
 && cd /opt/mujoco_menagerie && git sparse-checkout set --no-cone /unitree_g1 /LICENSE && git checkout "$MENAGERIE_COMMIT" \
 && echo "$MENAGERIE_COMMIT" > COMMIT && rm -rf .git

FROM python:3.11.13-slim-bookworm AS pybase
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MENAGERIE_DIR=/opt/mujoco_menagerie DATA_ROOT=/data
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libosmesa6 libglib2.0-0 \
      curl tini && rm -rf /var/lib/apt/lists/* \
 && groupadd -g 1000 oph && useradd -m -u 1000 -g 1000 oph && mkdir -p /data && chown oph:oph /data
COPY --from=menagerie /opt/mujoco_menagerie /opt/mujoco_menagerie

# ---- GVHMR + GMR code and their Python environments
FROM python:3.11.13-slim-bookworm AS hmr
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PYTHON_PREFERENCE=only-managed
ARG GVHMR_COMMIT=ee960bb6e2ea2d381aa97f08e9b71ef320b624b1
ARG GMR_COMMIT=25f56db79ac411258b377b6d4ccba0c8ff3372ac
RUN git clone https://github.com/zju3dv/GVHMR /opt/GVHMR && git -C /opt/GVHMR checkout "$GVHMR_COMMIT" \
 && git clone https://github.com/YanjieZe/GMR /opt/GMR && git -C /opt/GMR checkout "$GMR_COMMIT" \
 && rm -rf /opt/GVHMR/.git /opt/GMR/.git /opt/GMR/assets/body_models
COPY docker/worker-gvhmr/constraints-gvhmr.txt docker/worker-gvhmr/constraints-gmr.txt /tmp/
# GVHMR: its requirements.txt without the notebook/dev tools; chumpy and cython_bbox have old setup.py files that
# import numpy/pip at build time -> built without isolation after numpy/cython are in the venv.
RUN uv venv --python 3.10.18 /opt/venv-gvhmr \
 && P=/opt/venv-gvhmr/bin/python \
 && uv pip install --python $P pip==24.0 setuptools==69.5.1 wheel numpy==1.23.5 Cython==3.3.2 \
 && uv pip install --python $P --no-build-isolation chumpy==0.70 cython_bbox==0.1.5 \
 && grep -v -E "^(jupyter|ipdb|black|chumpy|cython_bbox)\b" /opt/GVHMR/requirements.txt > /tmp/req-gvhmr.txt \
 && uv pip install --python $P --index-strategy unsafe-best-match -c /tmp/constraints-gvhmr.txt -r /tmp/req-gvhmr.txt \
 && uv pip install --python $P --no-deps -e /opt/GVHMR
# GMR: CPU torch is enough (it only runs the SMPL-X body model forward pass).
RUN uv venv --python 3.10.18 /opt/venv-gmr \
 && P=/opt/venv-gmr/bin/python \
 && uv pip install --python $P --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu" \
 && uv pip install --python $P -c /tmp/constraints-gmr.txt smplx==0.1.28 -e /opt/GMR

# ---- service
FROM pybase
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY docker/worker-extract/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt pytest==8.4.1
COPY --from=hmr /opt/python /opt/python
COPY --from=hmr /opt/venv-gvhmr /opt/venv-gvhmr
COPY --from=hmr /opt/venv-gmr /opt/venv-gmr
COPY --from=hmr --chown=oph:oph /opt/GVHMR /opt/GVHMR
COPY --from=hmr --chown=oph:oph /opt/GMR /opt/GMR
# checkpoints + body models (build context "gvhmr_checkpoints"); GMR reads the same SMPL-X files via a symlink
# numeric mode: symbolic --chmod is ignored by BuildKit; host files can be 0750 (SMPL-X downloads are)
COPY --from=gvhmr_checkpoints --chmod=0755 . /opt/GVHMR/inputs/checkpoints/
RUN for f in body_models/smplx/SMPLX_NEUTRAL.npz body_models/smpl/SMPL_NEUTRAL.pkl gvhmr/gvhmr_siga24_release.ckpt \
             "hmr2/epoch=10-step=25000.ckpt" vitpose/vitpose-h-multi-coco.pth yolo/yolov8x.pt; do \
      test -s "/opt/GVHMR/inputs/checkpoints/$f" || { echo "missing checkpoint $f in GVHMR_CHECKPOINTS_DIR"; exit 1; }; done \
 && mkdir -p /opt/GMR/assets/body_models \
 && ln -s /opt/GVHMR/inputs/checkpoints/body_models/smplx /opt/GMR/assets/body_models/smplx \
 && mkdir -p /opt/GVHMR/outputs && chown oph:oph /opt/GVHMR/outputs \
 && /opt/venv-gvhmr/bin/python -c "import torch, pytorch3d, hmr4d, ultralytics, chumpy; print('gvhmr env ok', torch.__version__)" \
 && /opt/venv-gmr/bin/python -c "import general_motion_retargeting, mink, smplx; print('gmr env ok')"
COPY --chown=oph:oph oph /opt/oph
COPY --chown=oph:oph platform/common /opt/platform/common
COPY --chown=oph:oph platform/workers /opt/platform/workers
COPY --chown=oph:oph tests /opt/tests
ENV PYTHONPATH=/opt/oph:/opt/platform/common:/opt/platform/workers \
    GVHMR_HOME=/opt/GVHMR GMR_HOME=/opt/GMR GVHMR_PYTHON=/opt/venv-gvhmr/bin/python GMR_PYTHON=/opt/venv-gmr/bin/python \
    YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/mpl
WORKDIR /opt/oph
USER oph
RUN python -c "import glob; fs = glob.glob('/opt/GVHMR/inputs/checkpoints/**/*.*', recursive=True); \
[open(f, 'rb').read(1) for f in fs]; open('/opt/GMR/assets/body_models/smplx/SMPLX_NEUTRAL.npz', 'rb').read(1); \
print(len(fs), 'checkpoint files readable by oph')"
ENTRYPOINT ["tini", "--"]
CMD ["python", "-m", "oph_workers.run", "extract_gvhmr"]
