#!/usr/bin/env bash
# The small run before the session, 15 minutes at most: why the fourth start failed, whether a pod
# can stop itself, and whether a new name restarts it. It starts a rented machine, so it needs its
# own yes. Run it on the computer that rents, with the account's key in RUNPOD_API_KEY:
#
#   bash first_run.sh card     on the stopped pod of the fourth start, $0.18 at most
#   bash first_run.sh cpu      when that machine has no free card: a new processor-only pod, 2 cents
#
# The account's key stays on this computer. The pod uses the one Runpod gives it. The call that
# starts the pod gives it a stop time 15 minutes ahead. Everything is kept in results/first-run-*.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
MODE=${1:-}
case $MODE in card|cpu) ;; *) echo "say where: first_run.sh card, or first_run.sh cpu"; exit 2;; esac
[ -n "${RUNPOD_API_KEY:-}" ] || { echo "put the account's key in RUNPOD_API_KEY first"; exit 2; }
PODS=https://api.runpod.io/v2/pods KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
[ -f "$KEY.pub" ] || { echo "no key at $KEY: name the one the pod knows in SSH_KEY"; exit 2; }
OUT=${OUT:-results}/first-run-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT" || exit 1
api() { curl -sS -m 60 -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' "$@"; }
field() {                                   # one field of an answer, such as ssh.direct.host, or nothing
  python3 -c 'import json, sys
try:
    x = json.load(sys.stdin)
    for k in sys.argv[1].split("."):
        x = (x or {}).get(k)
except (ValueError, AttributeError):
    x = None
print("" if x is None else x)' "$1"
}
OPTIONS=(-i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$OUT/known_hosts"
         -o ConnectTimeout=15 -o ServerAliveInterval=15)
# The pod's own variables, from its first process as session.sh reads them.
OWN='while IFS= read -r -d "" kv; do case $kv in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ'
on_pod() { ssh "${OPTIONS[@]}" -p "$PORT" "root@$IP" "$OWN; cd $ON_POD && $1"; }
reach() {                                   # its address, which a restart can change, then the 2 files
  local now
  for _ in $(seq 30); do
    now=$(api "$PODS/$ID") IP=$(printf %s "$now" | field ssh.direct.host) PORT=$(printf %s "$now" | field ssh.direct.port)
    [ -n "$IP" ] && ssh "${OPTIONS[@]}" -p "$PORT" "root@$IP" "mkdir -p $ON_POD/results" &&
      scp "${OPTIONS[@]}" -P "$PORT" stop_pod.py last_words.py "root@$IP:$ON_POD/" && return
    sleep 10
  done
  return 1
}
by_hand() {
  echo "$1"
  api -d '{"action": "stop"}' "$PODS/$ID/action" > /dev/null
  echo "asked Runpod to stop pod $ID with the account's key: see in its list that it is EXITED"
  exit 1
}

small_run() {
  local stop_at made before after name status now
  stop_at=$(python3 -c 'import time; print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 900)))')

  # 1. The pod, with its stop time in the call that starts it.
  if [ "$MODE" = card ]; then
    ID=${POD:-a8ffhbwya0szdx}               # aie-ch08-l4-d
    ON_POD=/workspace/aie/ch08-inference-engines/01_main-chapter-code/measure
    made=$(api -d '{"action": "start", "stopAt": "'"$stop_at"'"}' "$PODS/$ID/action")
    if [ "$(printf %s "$made" | field id)" != "$ID" ]; then
      echo "the pod did not start: $made"
      echo "when it says that no card is free, run: bash first_run.sh cpu"
      return 1
    fi
  else
    ON_POD=/root/ch08
    made=$(api -d '{"name": "aie-ch08-stop-test", "cloud": "SECURE", "image": "runpod/base:3.1.1-ubuntu2404",
      "disk": 10, "cpu": {"id": "cpu3c", "vcpuCount": 2}, "ports": ["22/tcp"], "stopAt": "'"$stop_at"'",
      "env": {"PUBLIC_KEY": "'"$(cat "$KEY.pub")"'"}}' "$PODS")
    ID=$(printf %s "$made" | field id)
    [ -n "$ID" ] || { echo "no pod was created: $made"; return 1; }
  fi
  echo "pod $ID, which Runpod stops at $stop_at if nothing else does"
  reach || by_hand "FAILED: pod $ID could not be reached"

  # 2. Why the fourth start ended. Its log leaves the pod first.
  if [ "$MODE" = card ]; then
    scp "${OPTIONS[@]}" -P "$PORT" "root@$IP:$ON_POD/results/logs/smoke-sglang.log" "$OUT/" ||
      by_hand "FAILED: SGLang's log could not be copied"
    tail -n 40 "$OUT/smoke-sglang.log" | cut -c1-400
    grep -qE 'OutOfMemoryError|CUDA out of memory|CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY' "$OUT/smoke-sglang.log" ||
      by_hand "STOP HERE: SGLang's log does not say the card ran out of memory, so the fix answers another fault"
    echo "1 of 4 PASSED: SGLang ran out of the card's memory"
  else
    on_pod "echo '{\"arms\": {\"test\": {\"ok\": false, \"error\": \"a test of the name\"}}}' > results/smoke.json"
    echo "1 of 4 STAYS OPEN: the reason SGLang failed is on the card's pod"
  fi

  # 3. Can the pod's own key read the pod? Both raw answers, with the key hidden.
  if on_pod "python3 stop_pod.py --check"; then echo "2 of 4 PASSED: Runpod knows the pod by its own key"
  else echo "2 of 4 FAILED: the session would refuse this pod at minute 0"; fi

  # 4. The stop time and the name, then whether the container restarted: its first process is new.
  before=$(on_pod "cut -d ' ' -f 22 /proc/1/stat")
  on_pod "python3 last_words.py 1"
  sleep 30
  reach || by_hand "FAILED: the pod could not be reached after its new name"
  name=$(api "$PODS/$ID" | field name)
  after=$(on_pod "cut -d ' ' -f 22 /proc/1/stat")
  case $name in
    *" FAILED: "*) echo "3 of 4 PASSED: the pod's name is now: $name";;
    *) echo "3 of 4 FAILED: the pod's name is still: $name";;
  esac
  if [ -z "$before" ] || [ -z "$after" ]; then echo "whether the new name restarted the container was not read"
  elif [ "$before" = "$after" ]; then echo "the new name did not restart the container"
  else echo "THE NEW NAME RESTARTED THE CONTAINER: boot.sh has to find 'stopping the pod' in session.out"; fi

  # 5. The stop. It passed when Runpod lists the pod as EXITED before its stop time.
  on_pod "python3 stop_pod.py"
  for _ in $(seq 12); do
    status=$(api "$PODS/$ID" | field status)
    [ "$status" = EXITED ] && break
    sleep 5
  done
  now=$(date -u +%FT%TZ)
  if [ "$status" != EXITED ] || [[ ! "$now" < "$stop_at" ]]; then
    by_hand "4 of 4 FAILED: at $now Runpod lists the pod as ${status:-unknown}"
  fi
  echo "4 of 4 PASSED: the pod stopped itself by $now"
  # Only the pod this script made goes. The card's pod keeps its volume and its logs.
  if [ "$MODE" = cpu ]; then api -X DELETE "$PODS/$ID" && echo "deleted pod $ID"; fi
}
small_run 2>&1 | tee "$OUT/run.log"
exit "${PIPESTATUS[0]}"
