#!/usr/bin/env bash
# The whole rented session, from the installs to stopping the machine. Run it in tmux:
#
#   tmux new -d -s ch08 'SESSION_START=<when the pod was created, date +%s> bash session.sh'
#
# The pod needs a volume disk at /workspace with this repository on it. Stopping a pod erases
# everything outside its volume, results included, so the script refuses to start anywhere
# else, before it installs or measures anything.
#
# It ends at 530 minutes or $6.10, whichever comes first (budget.py), counted from
# SESSION_START, and it stops the pod however it ends: finished, failed, or out of time.
# Set the pod's own stop time (stopAt) to the same moment when you create it: Runpod then
# stops the pod even if this script never runs. A stopped pod still bills its volume disk,
# so copy the results off and delete it.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HERE=$PWD

# A shell opened with exec or ssh can lack the pod's own variables; the first process has them.
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do case $kv in RUNPOD_*) export "${kv?}";; esac; done < /proc/1/environ
fi
export SESSION_START=${SESSION_START:-$(( $(date +%s) - $(ps -o etimes= -p 1 | tr -d ' ') ))}
export HF_HOME=${HF_HOME:-$HOME/hf} PYTHONDONTWRITEBYTECODE=1
# The limit in seconds, or a refusal when the results would not survive the stop.
LIMIT=$(python3 budget.py) || { echo "nothing was started, and the pod is still running"; exit 2; }
# The environments and the models can be lost; the results, beside this script, cannot.
V=$HOME/venvs M=$HOME/models LOG=$HERE/results/logs
mkdir -p "$V" "$M" "$LOG"

stop_machine() {
  # The archive is a convenience: the files it holds are already on the volume, so a failed
  # archive loses nothing, and a pod left running for it would pass the session's limit.
  if tar czf "$HERE/ch08-results.tgz" --exclude m05-trace --exclude adapters results; then
    echo "results in $HERE/ch08-results.tgz"
  else
    echo "no archive could be written: the results are the files in $HERE/results"
  fi
  sync
  echo "$(date -u +%FT%TZ) stopping the pod"
  [ -n "${RUNPOD_POD_ID:-}" ] || { echo "RUNPOD_POD_ID is not set: STOP THE MACHINE BY HAND"; return; }
  runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" ||
    echo "the pod did not stop: STOP THE MACHINE BY HAND"
}

if [ "${1:-}" != steps ]; then
  # The outer half holds the hard limit, apart from run.py's own: `timeout` ends the steps
  # even when an install or a script hangs, and the pod stops whatever they returned.
  LEFT=$(( SESSION_START + LIMIT - $(date +%s) ))
  CODE=1
  if [ "$LEFT" -gt 0 ]; then
    echo "the session ends in $(( LEFT / 60 )) minutes at the latest"
    timeout -k 60 "$LEFT" bash "$HERE/session.sh" steps
    CODE=$?
    [ "$CODE" -eq 124 ] && echo "stopped: the session's time is up"
  else
    echo "no time left: check SESSION_START"
  fi
  stop_machine
  exit "$CODE"
fi

# ---------------------------------------------------------------- installs, side by side
# Each engine has its own environment, because their PyTorch pins differ. `uv venv` makes no
# pip, so every install names its environment with -p.
command -v uv >/dev/null || pip install -q uv || exit 1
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
install() { timeout 45m bash "$HERE/session.sh" steps "$1" > "$LOG/install-$1.log" 2>&1; }
install vllm & P1=$!
install sglang & P2=$!
install trtllm & P3=$!
installed() {
  wait "$2" && { echo "$1 installed"; return; }
  echo "$1 did not install:"; tail -5 "$LOG/install-$1.log"; return 1
}
installed vllm $P1 || exit 1
installed sglang $P2 || exit 1
installed trtllm $P3               # the chapter stands without its run; smoke records why

# ---------------------------------------------------------------- smoke first, then the rest
RUN=("$V/vllm/bin/python" run.py --vllm-bin "$V/vllm/bin" --sglang-bin "$V/sglang/bin"
     --trtllm-bin "$V/trtllm/bin" --yarn-dir "$M/qwen2.5-7b-yarn" --trtllm-dir "$M/qwen2.5-7b-yarn-fp8")
"${RUN[@]}" all 2>&1 | tee -a "$LOG/session.log"
CODE=${PIPESTATUS[0]}
"${RUN[@]}" report 2>&1 | tee "$HERE/results/report.txt"
exit "$CODE"
