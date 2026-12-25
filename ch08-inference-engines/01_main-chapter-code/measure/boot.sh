# The pod's start command: `bash -c` runs this whole text when the pod is created, and again each
# time its container restarts. README.md says how to send it. It needs 2 of the pod's variables:
#
#   CH08_COMMIT   the commit the session has to run, all 40 characters
#   CH08_USED_S   seconds of the session's limit that earlier pods already spent, or 0
#
# On 2026-12-25 a fifth pod would have fetched the fourth one's code from GitHub, because the fix
# was not pushed. So a commit that is not the one expected stops the pod instead of the session.
(
export HOME=${HOME:-/root}; V=${VOL:-/workspace}; cd "$V" || exit 1
stop_here() {
  # Nothing fetched is trusted here, not even its stop_pod.py: Runpod's 2 addresses, asked once a
  # minute with the pod's own key until the pod is gone. The stop time is the other way out.
  while :; do
    echo "$(date -u +%FT%TZ) $1: this pod stops"
    python3 -c 'import json, os, urllib.request
api, pod = os.environ.get("STOP_API", "https://api.runpod.io"), os.environ["RUNPOD_POD_ID"]
head = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]}
query = "mutation stopPod($podId: String!) { podStop(input: {podId: $podId}) { id } }"
for path, body in (("/graphql", {"query": query, "variables": {"podId": pod}}),
                   ("/v2/pods/" + pod + "/action", {"action": "stop"})):
    try:
        r = urllib.request.urlopen(urllib.request.Request(api + path, json.dumps(body).encode(), head), timeout=20)
        print(path, r.status, r.read(120))
    except Exception as e:
        print(path, type(e).__name__, e)'
    sleep "${STOP_AGAIN_S:-60}"
  done
}
if grep -qs 'stopping the pod' session.out; then
  echo "$(date -u +%FT%TZ) the session already ended here: not started again"
else
  [ -s t0 ] || echo $(( $(date +%s) - 60 - ${CH08_USED_S:-0} )) > t0
  # Each try has a folder of its own, so one that broke off is never taken for the repository.
  for i in 1 2 3 4 5; do
    [ -d aie/.git ] && break
    D=aie-$(date +%s)-$i
    git clone -q --depth 1 -b measure-first-ch08 https://github.com/paolo-perrone/ai-inference-engineering.git "$D" &&
      mv "$D" aie || sleep 5
  done
  GOT=$(git -C aie rev-parse HEAD 2> /dev/null)
  echo "code ${GOT:-none}, expected ${CH08_COMMIT:-none}"
  if [ -z "$GOT" ] || [ "$GOT" != "${CH08_COMMIT:-}" ]; then
    stop_here "this is not the code the session needs" &
  else
    tmux new -d -s ch08 "cd $V/aie/ch08-inference-engines/01_main-chapter-code/measure && SESSION_START=$(cat t0) bash session.sh >> $V/session.out 2>&1"
    echo "$(date -u +%FT%TZ) session started, t0 $(cat t0)"; tmux ls
  fi
fi
) >> "${VOL:-/workspace}/boot.out" 2>&1
exec ${START:-/start.sh}
