# syntax=docker/dockerfile:1.7
# Web UI: React/Vite build served by unprivileged nginx (port 8080), which also proxies /api (+WebSockets) to the
# API and /tensorboard/ to TensorBoard behind the API login (auth_request).
FROM python:3.11.13-slim-bookworm AS menagerie
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
ARG MENAGERIE_COMMIT=eea4c7431b63da8278b0ff31638e0b0e941cec0e
RUN git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie /opt/mujoco_menagerie \
 && cd /opt/mujoco_menagerie && git sparse-checkout set --no-cone /unitree_g1 /LICENSE && git checkout "$MENAGERIE_COMMIT" \
 && echo "$MENAGERIE_COMMIT" > COMMIT && rm -rf .git

# robot.json + compiled meshes (GLB) for the three.js pose editor, from the same G1 model the motions use
FROM python:3.11.13-slim-bookworm AS robot
RUN pip install --no-cache-dir mujoco==3.11.0 numpy==2.2.6 trimesh==5.2.5
COPY --from=menagerie /opt/mujoco_menagerie /opt/mujoco_menagerie
COPY platform/web/tools/export_robot.py /tmp/export_robot.py
RUN python /tmp/export_robot.py /opt/mujoco_menagerie/unitree_g1/scene.xml /robot

FROM node:20.19.5-alpine3.21 AS build
WORKDIR /app
COPY platform/web/package.json platform/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY platform/web/ ./
COPY --from=robot /robot ./public/robot
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.27.5-alpine
COPY docker/web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
