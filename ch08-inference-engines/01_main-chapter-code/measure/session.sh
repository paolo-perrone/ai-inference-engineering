#!/usr/bin/env bash
# The whole rented session, from the installs to stopping the machine. Run it in tmux:
#
#   tmux new -d -s ch08 'SESSION_START=<when the pod was created, date +%s> bash session.sh'
#
# The pod needs a volume disk at /workspace with this repository on it. Stopping a pod erases
# everything outside its volume, results included, so the script refuses to start anywhere
# else, before it installs or measures anything.
#
# Create the pod with its stop time (stopAt) 15 minutes ahead, and boot.sh as its start command.
# Move the stop time only once /workspace/session.out says "vLLM and SGLang are installed", to the
# time that line names: before it, nothing has shown that the pod can stop itself or that the
# installs end. A pod that waits for a laptop bills until its stop time: on 2026-12-24 one idled
# for 8 hours that way, $5.80.
#
# It ends at 530 minutes or $6.10, whichever comes first (budget.py), counted from
# SESSION_START, and it stops the pod however it ends: finished, failed, or out of time.
# A stopped pod still bills its volume disk, so copy the results off and delete it.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HERE=$PWD

# A shell opened with exec or ssh can lack the pod's own variables; the first process has them.
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do case $kv in RUNPOD_*) export "${kv?}";; esac; done < /proc/1/environ
fi
export SESSION_START=${SESSION_START:-$(( $(date +%s) - $(ps -o etimes= -p 1 | tr -d ' ') ))}
# Runpod's images point every cache at the volume, which holds 10 GB of results and no models,
# and turn on a download helper that these environments do not have.
export HF_HOME=$HOME/hf UV_CACHE_DIR=$HOME/.cache/uv PIP_CACHE_DIR=$HOME/.cache/pip
export HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONDONTWRITEBYTECODE=1
# The 3 installs share one download folder, so one waits while another fetches a file both
# need. uv gives up after 5 minutes, and on 2026-12-24 a slow host took longer: SGLang's
# install failed. The wait is now as long as an install may take.
export UV_LOCK_TIMEOUT=2700
# The limit in seconds, or a refusal when the results would not survive the stop.
LIMIT=$(python3 budget.py) || { echo "nothing was started, and the pod is still running"; exit 2; }
# The environments and the models can be lost; the results, beside this script, cannot.
V=$HOME/venvs M=$HOME/models LOG=$HERE/results/logs
mkdir -p "$V" "$M" "$LOG"

stop_machine() {
  # First of all, because boot.sh starts nothing once session.out holds this line. The new name
  # below may reset the pod, and a second session would then write over this one's logs.
  echo "$(date -u +%FT%TZ) stopping the pod"
  # The archive is a convenience: the files it holds are already on the volume, so a failed
  # archive loses nothing, and a pod left running for it would pass the session's limit.
  if tar czf "$HERE/ch08-results.tgz" --exclude m05-trace --exclude adapters results; then
    echo "results in $HERE/ch08-results.tgz"
  else
    echo "no archive could be written: the results are the files in $HERE/results"
  fi
  sync
  # On every ending the pod's stop time becomes 10 minutes from now, the way out when the stop
  # below does not work. What failed goes into the pod's name, which the stop keeps, so it is not
  # lost when nobody is copying. Whatever this returns, the pod stops.
  timeout 120 python3 last_words.py "${1:-1}" || true
  # A stopped pod's files cannot be read until its card is free again, so whoever is copying
  # the results gets one more minute for the last lines.
  sleep "${PAUSE:-60}"
  [ -n "${RUNPOD_POD_ID:-}" ] || { echo "RUNPOD_POD_ID is not set: STOP THE MACHINE BY HAND"; return; }
  # This never returns on a pod: the stop ends it with everything else. A yes from Runpod is no
  # stopped pod, and a network that is out longer than the first 6 tries must not leave the pod
  # billing, so it asks once a minute (chapter 11's loop).
  local once=
  while :; do
    ask_for_the_stop $once || echo "the pod did not stop: STOP THE MACHINE BY HAND"
    once=--once
    sleep "${STOP_AGAIN_S:-60}"
    echo "$(date -u +%FT%TZ) the pod is still here: asking again"
  done
}

ask_for_the_stop() {
  # Runpod's own API, with the pod's own key. `runpodctl` is no part of the image: on
  # 2026-12-24 this chapter's pods had it and chapter 11's did not, on the same image. Where it
  # is there, it is the second way, and its command is the older "stop pod", not "pod stop".
  python3 stop_pod.py "$@" && return
  command -v runpodctl > /dev/null && { runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID"; }
}

if [ "${1:-}" != steps ]; then
  # The outer half holds the hard limit, apart from run.py's own: `timeout` ends the steps
  # even when an install or a script hangs, and the pod stops whatever they returned.
  LEFT=$(( SESSION_START + LIMIT - $(date +%s) ))
  CODE=1
  if [ "$LEFT" -gt 0 ]; then
    echo "the session ends in $(( LEFT / 60 )) minutes at the latest. Leave the pod's stop time where it is until this file says vLLM and SGLang are installed"
    timeout -k 60 "$LEFT" bash "$HERE/session.sh" steps
    CODE=$?
    [ "$CODE" -eq 124 ] && echo "stopped: the session's time is up"
  else
    echo "no time left: check SESSION_START"
  fi
  echo "the session ended with exit code $CODE"
  stop_machine "$CODE"
  exit "$CODE"
fi

# Minute 0: a pod that could not stop itself would bill until its stop time, so it is asked
# before anything is installed. `runpodctl` is no way round a refusal: it uses the same key.
if [ -n "${RUNPOD_POD_ID:-}" ] && [ -z "${2:-}" ]; then
  python3 stop_pod.py --check || exit 1
fi

# ---------------------------------------------------------------- installs, side by side
# Each engine has its own environment, because their PyTorch pins differ. `uv venv` makes no
# pip, so every install names its environment with -p.
# The image ships an older uv, which can pick another SGLang; this is the version tested.
[ -n "${2:-}" ] || python3 -m pip install -q uv==0.13.7 || exit 1
hash -r
install_vllm() {
  uv venv -q --python 3.12 "$V/vllm" &&
  uv pip install -q -p "$V/vllm" vllm==0.30.0 fastokens==0.3.7 --torch-backend=cu130 &&
  uv pip install -q -p "$V/vllm" --no-deps arctic-inference==0.1.1 &&
  uv pip install -q -p "$V/vllm" --no-deps -e "$HERE/../beneath" &&
  "$V/vllm/bin/python" run.py prepare --yarn-dir "$M/qwen2.5-7b-yarn"
}
install_sglang() {
  uv venv -q --python 3.12 "$V/sglang" &&
  uv pip install -q -p "$V/sglang" sglang==0.5.20 --torch-backend=cu130
}
install_trtllm() {
  # NVIDIA's install page at 1.2.1: PyTorch 2.9.1 built for CUDA 13.0, and OpenMPI. PyPI's
  # own build of that PyTorch is for CUDA 12 and leaves TensorRT-LLM unusable. The wheel is
  # on NVIDIA's index, for Python 3.10 and 3.12.
  { apt-get -qq update && apt-get -qq -y install libopenmpi-dev; } &&
  uv venv -q --python 3.12 "$V/trtllm" &&
  uv pip install -q -p "$V/trtllm" torch==2.9.1 torchvision tensorrt_llm==1.2.1 \
    --torch-backend=cu130 --extra-index-url https://pypi.nvidia.com
}
case ${2:-} in vllm|sglang|trtllm) "install_$2"; exit;; esac
install() { timeout 45m bash "$HERE/session.sh" steps "$1"; echo $? > "$V/$1.exit"; }
WAITING=" vllm sglang trtllm" SAID=
for e in $WAITING; do rm -f "$V/$e.exit"; done
for e in $WAITING; do install "$e" > "$LOG/install-$e.log" 2>&1 & done
# Each install is read the moment it ends. Without vLLM or SGLang there is no session, so the
# first of them to fail ends it, and the pod does not bill for the installs still running.
while [ -n "$WAITING" ]; do
  STILL=""
  for e in $WAITING; do
    if [ ! -s "$V/$e.exit" ]; then STILL="$STILL $e"; continue; fi
    [ "$(cat "$V/$e.exit")" = 0 ] && { echo "$(date -u +%T) $e installed"; continue; }
    echo "$(date -u +%T) $e did not install:"; tail -5 "$LOG/install-$e.log"
    [ "$e" = trtllm ] || exit 1    # the chapter stands without its run; smoke records why
  done
  WAITING=$STILL
  # Only now is a longer stop time worth its risk. TensorRT-LLM may still be installing.
  case "$WAITING " in *" vllm "*|*" sglang "*) ;; *) [ -n "$SAID" ] || {
    echo "vLLM and SGLang are installed. Move the pod's stop time to $(python3 -c 'import sys, time
print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(float(sys.argv[1])))))' $(( SESSION_START + LIMIT )))"
    SAID=yes
  };; esac
  [ -z "$WAITING" ] || sleep 1
done

# ---------------------------------------------------------------- smoke first, then the rest
RUN=("$V/vllm/bin/python" run.py --vllm-bin "$V/vllm/bin" --sglang-bin "$V/sglang/bin"
     --trtllm-bin "$V/trtllm/bin" --yarn-dir "$M/qwen2.5-7b-yarn" --trtllm-dir "$M/qwen2.5-7b-yarn-fp8")
"${RUN[@]}" all 2>&1 | tee -a "$LOG/session.log"
CODE=${PIPESTATUS[0]}
"${RUN[@]}" report 2>&1 | tee "$HERE/results/report.txt"
exit "$CODE"
