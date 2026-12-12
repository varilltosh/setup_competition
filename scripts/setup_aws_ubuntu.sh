#!/usr/bin/env bash
# Prepare a fresh Ubuntu 22.04 / 24.04 EC2 instance (GPU or CPU) for the OPH platform, then (optionally) start it.
#
#   sudo scripts/setup_aws_ubuntu.sh                  install Docker, compose plugin, NVIDIA driver check + Container
#                                                     Toolkit, verify GPU in Docker, create .env, print SG advice
#   sudo scripts/setup_aws_ubuntu.sh --data /mnt/oph  also use an (already mounted) EBS volume as DATA_ROOT
#   sudo scripts/setup_aws_ubuntu.sh --start          also build and start the stack (docker compose up -d --build)
#   sudo scripts/setup_aws_ubuntu.sh --cpu            CPU-only instance: skip the NVIDIA parts, use the CPU override
#
# GPU instances: use an AMI with the NVIDIA driver (e.g. "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu
# 22.04/24.04)"), or pass --install-driver to install ubuntu-drivers' recommended driver (needs a reboot, then run the
# script again). Driver >= 570 is needed for the CUDA 12.8 images.
# Security group: open only 80 (and 443 with the optional Caddy HTTPS service); SSH 22 only from your own IP.
set -euo pipefail

CPU=0; START=0; DATA=""; DRIVER=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) CPU=1 ;; --start) START=1 ;; --data) DATA="$2"; shift ;; --install-driver) DRIVER=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac; shift
done
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
cd "$(dirname "$0")/.."
REPO=$(pwd)
OWNER=${SUDO_USER:-$(stat -c %U "$REPO")}
. /etc/os-release
case "$VERSION_ID" in 22.04|24.04) ;; *) echo "!! tested on Ubuntu 22.04/24.04, this is $PRETTY_NAME" ;; esac
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "base packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q ca-certificates curl gnupg git python3 jq

say "Docker Engine + compose plugin (docker.com apt repository)"
if ! command -v docker >/dev/null || ! docker compose version >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $VERSION_CODENAME stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -q
  apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker
usermod -aG docker "$OWNER" || true
docker --version; docker compose version

if [ "$CPU" = 0 ]; then
  say "NVIDIA driver"
  if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
    if [ "$DRIVER" = 1 ]; then
      apt-get install -y -q ubuntu-drivers-common
      ubuntu-drivers install --gpgpu
      echo "Driver installed. REBOOT now (sudo reboot), then run this script again."; exit 0
    fi
    echo "!! nvidia-smi does not work. Use a GPU AMI with the NVIDIA driver, or re-run with --install-driver."
    echo "   (\"Driver/library version mismatch\" after an automatic driver update: reboot.)"
    echo "   For a CPU-only instance re-run with --cpu."
    exit 1
  fi
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "$DRV" -ge 570 ] || echo "!! driver $DRV < 570: the CUDA 12.8 training image needs >= 570 (set TORCH_INDEX to cu126 in .env for older drivers)"

  say "NVIDIA Container Toolkit"
  if ! command -v nvidia-ctk >/dev/null; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update -q
    apt-get install -y -q nvidia-container-toolkit
  fi
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker

  say "verify: GPU inside a container"
  docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi \
    || { echo "!! GPU not usable from Docker (see output above)"; exit 1; }
fi

say ".env"
if [ ! -f .env ]; then
  cp .env.example .env
  PW=$(head -c 24 /dev/urandom | base64 | tr -d '/+=' | cut -c1-24)
  sed -i "s/^APP_PASSWORD=.*/APP_PASSWORD=$PW/" .env
  sed -i "s/^SESSION_SECRET=.*/SESSION_SECRET=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')/" .env
  chown "$OWNER": .env; chmod 600 .env
  echo "created .env with a random APP_PASSWORD: $PW   (change it in .env if you like)"
else
  echo ".env exists, kept"
fi
if [ -n "$DATA" ]; then
  mountpoint -q "$DATA" || echo "!! $DATA is not a mount point (attach + mount the EBS volume first, add it to /etc/fstab)"
  mkdir -p "$DATA"; chown -R 1000:1000 "$DATA"
  sed -i "s#^DATA_ROOT=.*#DATA_ROOT=$DATA#" .env
  echo "DATA_ROOT=$DATA (owned by uid 1000, the containers' user)"
fi
[ "$CPU" = 1 ] && sed -i "s#^TORCH_INDEX=.*#TORCH_INDEX=https://download.pytorch.org/whl/cpu#" .env

COMPOSE="docker compose -f docker-compose.yml"; [ "$CPU" = 1 ] && COMPOSE="$COMPOSE -f docker-compose.cpu.yml"
if [ "$START" = 1 ]; then
  say "build + start ($COMPOSE)"
  env OPH_PLATFORM_COMMIT="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)" $COMPOSE up -d --build
  $COMPOSE ps
fi

say "security group / next steps"
IP=$(curl -fsS -m 2 -H "X-aws-ec2-metadata-token: $(curl -fsS -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' 2>/dev/null)" \
     http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo "<public-ip>")
cat <<EOF
Inbound rules for this instance's security group:
  TCP 80   0.0.0.0/0         web UI (password login from .env)
  TCP 443  0.0.0.0/0         only if you enable the caddy HTTPS service (set DOMAIN in .env)
  TCP 22   <your-ip>/32      SSH, from your own address only
Nothing else: Redis, the API and TensorBoard are not published (TensorBoard is behind the login at /tensorboard/).

Start:   $COMPOSE up -d --build
Open:    http://$IP/
Test:    scripts/smoke_test.sh$([ "$CPU" = 1 ] && echo " --cpu")
Log out and in again (or 'newgrp docker') so '$OWNER' can use docker without sudo.
EOF
