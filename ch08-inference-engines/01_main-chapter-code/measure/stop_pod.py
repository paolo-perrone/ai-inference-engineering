#!/usr/bin/env python3
"""Stop the Runpod pod this runs on, with the pod's own key and nothing installed.

  python3 stop_pod.py           stop it, in 6 tries
  python3 stop_pod.py --once    stop it, in one try: session.sh sends this once a minute until the pod is gone
  python3 stop_pod.py --check   would that work here? Reads this pod at both addresses with the same key, prints both
                                answers with the key hidden, and changes nothing

Runpod gives every pod RUNPOD_POD_ID and RUNPOD_API_KEY, a key for that pod
(https://docs.runpod.io/pods/templates/environment-variables). `runpodctl` is no part of the image, and a host can
leave it out: on 2026-12-24 chapter 8's pod had it and chapter 11's did not, on the same image, so chapter 11's first
part ended with nothing to stop it. This makes the call the old runpodctl makes (v1.14.15, api/pod.go, StopPod), the
one that stopped chapter 8's pod, and then the one Runpod documents today.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = os.environ.get("STOP_API", "https://api.runpod.io")          # a test's own address
TRIES, WAIT_S = 6, float(os.environ.get("STOP_WAIT_S", 10))
STOP = "mutation stopPod($podId: String!) { podStop(input: {podId: $podId}) { id desiredStatus } }"
READ = "query pod($podId: String!) { pod(input: {podId: $podId}) { id desiredStatus } }"


def ask(path, body=None):
    """(HTTP status, the answer), with the pod's key. The status is None when Runpod was not reached."""
    key = os.environ.get("RUNPOD_API_KEY", "")
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            status, text = r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", errors="replace")
    except OSError as e:
        return None, f"{type(e).__name__}: {e}"
    text = text.replace(key, "<the key>") if key else text          # nothing here ever prints it
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text


def field(answer, name):
    """One field of a GraphQL answer's data, or {}."""
    return ((answer.get("data") or {}).get(name) or {}) if isinstance(answer, dict) else {}


def holds(answer, pod):
    """Whether one of Runpod's answers is about this pod: the v2 API's own `id`."""
    return isinstance(answer, dict) and answer.get("id") == pod


def reads(pod):
    """This pod, read at both addresses: (path, HTTP status, the answer, whether it holds this pod's id)."""
    status, answer = ask("/graphql", {"query": READ, "variables": {"podId": pod}})
    yield "/graphql", status, answer, status == 200 and field(answer, "pod").get("id") == pod
    status, answer = ask(f"/v2/pods/{pod}")
    yield f"/v2/pods/{pod}", status, answer, status == 200 and holds(answer, pod)


def why_not(show=False):
    """Why this pod could not stop itself, or None.

    Only an answer that holds this pod's own id counts. A status says too little: Runpod's GraphQL answers 200 with
    "Unauthorized" in the body to a request without a good key (seen on 2026-12-25), and its v2 API answers 403 to a
    key it knows and does not let through. A key that can read the pod is still not proof that it can stop it: the
    small first run in README.md is."""
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        return "RUNPOD_POD_ID is not set, so this machine cannot stop itself"
    if not os.environ.get("RUNPOD_API_KEY"):
        return "RUNPOD_API_KEY is not set, so this pod cannot stop itself"
    said, good = [], False
    for path, status, answer, ours in reads(pod):
        good = good or ours
        if show:                                                    # the pod's settings can hold a password
            print(f"{path} {status or 'not reached'}: " + str({**answer, "env": "<hidden>"} if isinstance(answer, dict) and "env" in answer else answer)[:1500])
        elif ours:
            return None
        said.append(f"{path} {status or 'not reached'}: {str(answer)[:120]}")
    return None if good else "this pod cannot stop itself, Runpod did not answer with this pod's id: " + "; ".join(said)


def stop(tries=TRIES):
    """Whether Runpod took the stop. 2 ways, several times, because the network can fail for a moment."""
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        print("RUNPOD_POD_ID is not set")
        return False
    for k in range(tries):
        if k:
            time.sleep(WAIT_S)
        status, first = ask("/graphql", {"query": STOP, "variables": {"podId": pod}})
        if status == 200 and field(first, "podStop").get("id") == pod:
            print(f"Runpod is stopping pod {pod}: {field(first, 'podStop').get('desiredStatus')}")
            return True
        second, answer = ask(f"/v2/pods/{pod}/action", {"action": "stop"})
        if second == 200 and holds(answer, pod):                    # it answers with the pod it stopped
            print(f"Runpod is stopping pod {pod}")
            return True
        print(f"try {k + 1} of {tries}: /graphql {status}: {str(first)[:160]}; /v2 {second}: {str(answer)[:160]}", flush=True)
    return False


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--once"], ["--check"]):
        sys.exit("stop_pod.py stops this pod. It takes nothing, --once or --check")
    if sys.argv[1:] == ["--check"]:
        why = why_not(show=True)
        print(why or "Runpod knows this pod by its own key")
        sys.exit(1 if why else 0)
    sys.exit(0 if stop(1 if sys.argv[1:] else TRIES) else 1)
