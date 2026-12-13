#!/usr/bin/env bash
# End-to-end smoke test on oph/data/dancevideo_14s.mp4:
#   extract (MediaPipe -> retarget) -> tiny training -> ONNX export (+parity) -> evaluation (4 episodes) -> assert outputs
#
#   scripts/smoke_test.sh            through the running stack (HTTP API + queue + workers), like the UI does.
#                                    Starts the stack if needed (GPU compose, or CPU override when no GPU is visible).
#   scripts/smoke_test.sh --cli      the copied CLI scripts directly in each image (docker run, no API/queue).
#   scripts/smoke_test.sh --unit     only the unit tests (pytest) inside the images.
#
# Options: --backend sb3|mjlab (default: mjlab if the train worker sees a GPU, else sb3), --cpu (force CPU override),
#          --keep (do not delete the smoke project), --no-unit (skip pytest).
# Needs: docker compose v2, curl, python3 (for JSON parsing). APP_PASSWORD is read from .env.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=api; BACKEND=""; CPU=0; KEEP=0; UNIT=1
while [ $# -gt 0 ]; do
  case "$1" in
    --cli) MODE=cli ;; --unit) MODE=unit ;; --backend) BACKEND="$2"; shift ;; --cpu) CPU=1 ;;
    --keep) KEEP=1 ;; --no-unit) UNIT=0 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac; shift
done

VIDEO=oph/data/dancevideo_14s.mp4
[ -f "$VIDEO" ] || { echo "missing $VIDEO"; exit 1; }
if [ "$CPU" = 0 ] && ! docker info 2>/dev/null | grep -i 'nvidia' >/dev/null; then CPU=1; fi
if [ "$CPU" = 0 ] && ! docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi >/dev/null 2>&1; then
  echo "!! GPU not usable from Docker (nvidia-smi failed in a container) -> CPU override"; CPU=1
fi
COMPOSE=(docker compose -f docker-compose.yml)
[ "$CPU" = 1 ] && COMPOSE+=(-f docker-compose.cpu.yml)
TAG=${OPH_TAG:-latest}
ok()   { printf '\033[32mOK\033[0m   %s\n' "$*"; }
fail() { printf '\033[31mFAIL\033[0m %s\n' "$*"; exit 1; }
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
need() { for f in "$@"; do [ -s "$f" ] || fail "missing output: $f"; done; ok "outputs: $*"; }

unit_tests() {
  step "unit tests (pytest inside the images)"
  docker run --rm -e MUJOCO_GL=osmesa -w /opt/tests "oph/api:$TAG" python -m pytest -q -p no:cacheprovider \
    test_schema.py test_scoring.py test_api.py test_editor.py test_gvhmr.py || fail "api image tests"
  docker run --rm -e MUJOCO_GL=osmesa -w /opt/tests "oph/sim-eval:$TAG" python -m pytest -q -p no:cacheprovider \
    test_stress_equivalence.py test_scoring.py || fail "sim-eval image tests"
  local gpu=(); [ "$CPU" = 0 ] && gpu=(--gpus all)
  docker run --rm "${gpu[@]}" -e MUJOCO_GL=osmesa -w /opt/tests "oph/worker-train:$TAG" python -m pytest -q \
    -p no:cacheprovider -W ignore::DeprecationWarning test_onnx_parity.py test_mjlab_motion.py test_watchdogs.py || fail "train image tests"
  if docker image inspect "oph/worker-gvhmr:$TAG" >/dev/null 2>&1; then   # optional image (COMPOSE_PROFILES=gvhmr)
    docker run --rm "${gpu[@]}" -e MUJOCO_GL=osmesa -w /opt/tests "oph/worker-gvhmr:$TAG" python -m pytest -q \
      -p no:cacheprovider -rs test_gvhmr.py || fail "gvhmr image tests"
  fi
  ok "unit tests"
}

# ------------------------------------------------------------------------------------------------ CLI mode
W=""
cleanup_cli() {
  local rc=$?
  if [ -n "$W" ]; then
    if [ "$KEEP" = 1 ]; then echo "kept $W"
    else docker run --rm -v "$W":/w alpine:3.21 rm -rf /w/p >/dev/null 2>&1 || true; rm -rf "$W"; fi
  fi
  exit $rc
}
cli() {
  W=$(mktemp -d); chmod 777 "$W"
  trap 'cleanup_cli' EXIT
  local gpu=(); [ "$CPU" = 0 ] && gpu=(--gpus all)
  local B=${BACKEND:-sb3}
  local RUN=(docker run --rm -v "$W":/w -e DATA_ROOT=/w)

  step "1/4 extract (worker-extract image, first 6 s of the video)"
  "${RUN[@]}" "oph/worker-extract:$TAG" python oph_extract.py --video data/dancevideo_14s.mp4 --out /w/p --start 0 --end 6
  need "$W"/p/input/video_norm.mp4 "$W"/p/poses/pose.npz "$W"/p/poses/pose_check.mp4 "$W"/p/motions/motion_raw.npz \
       "$W"/p/motions/quality.json "$W"/p/motions/preview.mp4
  "${RUN[@]}" "oph/worker-extract:$TAG" python -c "from oph_motion_io import validate_npz as v; print(v('/w/p/motions/motion_raw.npz'))"

  step "2/4 tiny training ($B, worker-train image)"
  if [ "$B" = sb3 ]; then
    "${RUN[@]}" "${gpu[@]}" "oph/worker-train:$TAG" python train.py --motion /w/p/motions/motion_raw.npz --steps 1e4 \
      --envs 4 --n-steps 256 --batch 256 --device cpu --save-every 5e3 --run-dir /w/p/train/smoke --no-progress-bar
    need "$W"/p/train/smoke/final/model.zip "$W"/p/train/smoke/final/vecnormalize.pkl "$W"/p/train/smoke/config.json
    step "3/4 ONNX export + parity"
    "${RUN[@]}" "oph/worker-train:$TAG" python tools/sb3_export_onnx.py --policy /w/p/train/smoke/final \
      --out /w/p/train/smoke/exports/final --samples 200
  else
    "${RUN[@]}" "${gpu[@]}" "oph/worker-train:$TAG" python tools/qpos_to_mjlab.py /w/p/motions/motion_raw.npz \
      --out /w/p/train/smoke/motion_mjlab.npz
    mkdir -p "$W"/p/train/smoke; echo '{"num_envs":64,"max_iterations":5,"save_interval":5,"motion_mjlab":"/w/p/train/smoke/motion_mjlab.npz"}' \
      > "$W"/p/train/smoke/launcher_config.json
    "${RUN[@]}" "${gpu[@]}" "oph/worker-train:$TAG" python tools/mjlab_train.py --config /w/p/train/smoke/launcher_config.json \
      --run-dir /w/p/train/smoke/checkpoints
    local ck; ck=$(ls "$W"/p/train/smoke/checkpoints/model_*.pt | sort -V | tail -1)
    step "3/4 ONNX export (mjlab_export.py)"
    "${RUN[@]}" "${gpu[@]}" "oph/worker-train:$TAG" python tools/mjlab_export.py --run-dir /w/p/train/smoke/checkpoints --ckpt "/w/p/train/smoke/checkpoints/$(basename "$ck")" \
      --motion /w/p/motions/motion_raw.npz --motion-mjlab /w/p/train/smoke/motion_mjlab.npz --out /w/p/train/smoke/exports/final
  fi
  need "$W"/p/train/smoke/exports/final/policy.onnx "$W"/p/train/smoke/exports/final/policy.json

  step "4/4 evaluation (sim-eval image, 4 episodes nominal + dr_v1, videos)"
  "${RUN[@]}" "oph/sim-eval:$TAG" python eval/stress.py --policy /w/p/train/smoke/exports/final --out /w/p/eval/smoke \
    --episodes 4 --conditions nominal,dr_v1 --video /w/p/input/video_norm.mp4
  check_eval "$W"/p/eval/smoke
}

check_eval() {
  local E=$1
  need "$E"/report.json "$E"/report.md "$E"/episodes.csv
  ls "$E"/videos/*.mp4 >/dev/null 2>&1 && ok "videos: $(ls "$E"/videos | tr '\n' ' ')" || fail "no evaluation videos"
  python3 - "$E" <<'PY' || fail "report.json content"
import json, sys, csv
d = sys.argv[1]
r = json.load(open(f"{d}/report.json"))
assert 0 <= r["overall_score"] <= 100, r["overall_score"]
for c in ("nominal", "dr_v1"):
    s = r["conditions"][c]["scores"]
    assert all(0 <= s[k] <= 100 for k in ("accuracy", "continuity", "balance", "overall")), s
rows = list(csv.DictReader(open(f"{d}/episodes.csv")))
assert len(rows) == 8, len(rows)
print("overall %.1f | " % r["overall_score"] + " | ".join(
    f"{c}: acc {v['scores']['accuracy']:.0f} cont {v['scores']['continuity']:.0f} bal {v['scores']['balance']:.0f}"
    for c, v in r["conditions"].items()))
PY
  ok "report.json scores in range, 8 episode rows"
}

# ------------------------------------------------------------------------------------------------ API mode
api_mode() {
  [ -f .env ] || { cp .env.example .env; sed -i "s/^APP_PASSWORD=.*/APP_PASSWORD=$(head -c 18 /dev/urandom | base64 | tr -d '/+=')/" .env; echo "created .env"; }
  set -a; . ./.env; set +a
  URL="http://127.0.0.1:${HTTP_PORT:-80}"
  step "stack up (${COMPOSE[*]})"
  # images already built (docker compose build) are reused as they are: a CUDA torch image also runs on CPU, so the
  # CPU override does not force a rebuild here. Missing images are built.
  local BUILD=(); for s in api web worker-extract worker-train sim-eval; do
    docker image inspect "oph/$s:$TAG" >/dev/null 2>&1 || BUILD=(--build); done
  OPH_PLATFORM_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) "${COMPOSE[@]}" up -d "${BUILD[@]}"
  for _ in $(seq 1 90); do curl -fsS "$URL/api/health" >/dev/null 2>&1 && break; sleep 2; done
  curl -fsS "$URL/api/health" >/dev/null || fail "API not healthy at $URL"
  ok "API healthy"
  CJ=$(mktemp)
  trap 'rm -f "$CJ"' EXIT
  C() { curl -fsS -b "$CJ" -c "$CJ" "$@"; }
  J() { python3 -c "import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1]))" "$1"; }
  C -H 'content-type: application/json' -d "{\"password\":\"$APP_PASSWORD\"}" "$URL/api/auth/login" >/dev/null || fail "login"
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/api/projects")" = 401 ] || fail "API reachable without login!"
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/tensorboard/")" = 401 ] || fail "TensorBoard reachable without login!"
  ok "auth enforced (API + TensorBoard)"

  wait_job() {   # $1 job id, $2 timeout s
    local t=0 st
    while :; do
      st=$(C "$URL/api/jobs/$1" | J 'd["status"]+" "+str(round(d["progress"] or 0,1))+"% "+(d["stage"] or "")')
      printf '\r   %-70s' "$st"
      case "$st" in done*) echo; return 0 ;; failed*|cancelled*|interrupted*)
        echo; C "$URL/api/jobs/$1" | J '(d["error"] or "")+"\n"+(d.get("traceback") or "")'; C "$URL/api/jobs/$1/log?tail=40" | J '"\n".join(d["lines"])'; return 1 ;; esac
      t=$((t+5)); [ $t -gt "$2" ] && { echo; fail "job $1 timed out"; }
      sleep 5
    done
  }

  PID=$(C -H 'content-type: application/json' -d '{"name":"smoke test"}' "$URL/api/projects" | J 'd["id"]')
  ok "project $PID"
  [ "$KEEP" = 1 ] || trap 'C -X DELETE "$URL/api/projects/'"$PID"'" >/dev/null 2>&1 || true; rm -f "$CJ"' EXIT

  step "upload video (chunked)"
  local SIZE; SIZE=$(stat -c %s "$VIDEO")
  local U; U=$(C -H 'content-type: application/json' -d "{\"project_id\":\"$PID\",\"kind\":\"video\",\"filename\":\"dancevideo_14s.mp4\",\"size\":$SIZE}" "$URL/api/uploads")
  local UID_ CH; UID_=$(echo "$U" | J 'd["id"]'); CH=$(echo "$U" | J 'd["chunk_size"]')
  local OFF=0
  while [ "$OFF" -lt "$SIZE" ]; do
    OFF=$(tail -c +$((OFF+1)) "$VIDEO" | head -c "$CH" | C -X PUT --data-binary @- -H 'content-type: application/octet-stream' "$URL/api/uploads/$UID_?offset=$OFF" | J 'd["received"]')
  done
  C -H 'content-type: application/json' -d '{}' "$URL/api/uploads/$UID_/complete" >/dev/null
  ok "uploaded $SIZE bytes"

  step "1/4 extract"
  local JID; JID=$(C -H 'content-type: application/json' -d '{"start_s":0,"end_s":6}' "$URL/api/projects/$PID/extract" | J 'd["id"]')
  wait_job "$JID" 1800 || fail "extract job"
  local G; G=$(C "$URL/api/gpu" | J 'd["gpu"]["available"]')
  local B=${BACKEND:-$([ "$G" = True ] && echo mjlab || echo sb3)}
  step "2/4 tiny training ($B; GPU visible to train worker: $G)"
  local CFG
  if [ "$B" = sb3 ]; then CFG='{"total_steps":10000,"num_envs":4,"n_steps":256,"batch":256,"save_every":5000,"device":"cpu"}'
  else CFG='{"num_envs":64,"max_iterations":5,"save_interval":5}'; fi
  JID=$(C -H 'content-type: application/json' -d "{\"backend\":\"$B\",\"motion\":\"motions/motion_raw.npz\",\"config\":$CFG,\"name\":\"smoke\"}" "$URL/api/projects/$PID/train" | J 'd["id"]')
  wait_job "$JID" 3600 || fail "train job"
  local RID; RID=$(C "$URL/api/jobs/$JID" | J 'd["params"]["run_id"]')
  step "3/4 ONNX export (done by the train job) -> check"
  local ST; ST=$(C "$URL/api/projects/$PID")
  echo "$ST" | J '[r for r in d["runs"] if r["run_id"]=="'"$RID"'"][0]["final_policy"]' | grep True >/dev/null || fail "no policy.onnx in run"
  [ "$(C -o /dev/null -w '%{http_code}' "$URL/api/projects/$PID/files/train/$RID/policy.onnx")" = 200 ] || fail "download policy.onnx"
  ok "train/$RID/policy.onnx (+policy.json, parity)"
  [ "$(curl -s -b "$CJ" -o /dev/null -w '%{http_code}' "$URL/api/projects/$PID/files/train/$RID/config.json")" = 200 ] || fail "run config.json"
  step "4/4 evaluation (4 episodes nominal + dr_v1)"
  JID=$(C -H 'content-type: application/json' -d "{\"policy\":\"train/$RID/exports/final\",\"episodes\":4,\"conditions\":[\"nominal\",\"dr_v1\"],\"videos\":true}" "$URL/api/projects/$PID/eval" | J 'd["id"]')
  wait_job "$JID" 3600 || fail "eval job"
  local EID; EID=$(C "$URL/api/jobs/$JID" | J 'd["params"]["eval_id"]')
  if [ "${DATA_ROOT:-oph-data}" = oph-data ]; then
    local T; T=$(mktemp -d)
    docker run --rm --user "$(id -u):$(id -g)" -v oph_oph-data:/data:ro -v "$T":/out alpine:3.21 cp -r "/data/projects/$PID/eval/$EID" /out/e
    check_eval "$T/e"; rm -rf "$T"
  else
    check_eval "${DATA_ROOT}/projects/$PID/eval/$EID"
  fi
  ok "web UI served: $(curl -s -o /dev/null -w '%{http_code}' "$URL/")"
}

case "$MODE" in
  unit) unit_tests ;;
  cli)  cli; [ "$UNIT" = 1 ] && unit_tests ;;
  api)  api_mode; [ "$UNIT" = 1 ] && unit_tests ;;
esac
step "smoke test passed ($MODE, $([ "$CPU" = 1 ] && echo CPU || echo GPU))"
