#!/usr/bin/env python3
"""Stop the Runpod pod this runs on, with the pod's own key and nothing installed.

  python3 stop_pod.py           stop it
  python3 stop_pod.py --check   would that work here? Asks Runpod one question with the same key, and changes nothing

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


def why_not():
    """Why this pod could not stop itself, or None.

    Runpod answers 401 to a key it does not know, so any other answer means the network and the key are good, and a
    pod's good key may stop the pod. Only the stop itself proves the rest."""
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        return "RUNPOD_POD_ID is not set, so this machine cannot stop itself"
    if not os.environ.get("RUNPOD_API_KEY"):
        return "RUNPOD_API_KEY is not set, so this pod cannot stop itself"
    said = []
    for path, body, good in (("/graphql", {"query": READ, "variables": {"podId": pod}}, (200,)), (f"/v2/pods/{pod}", None, (200, 403))):
        status, answer = ask(path, body)
        if status in good:
            return None
        said.append(f"{path} {status or 'not reached'}: {str(answer)[:120]}")
    return "this pod cannot stop itself, Runpod refused its key or was not reached: " + "; ".join(said)


def stop():
    """Whether Runpod took the stop. 2 ways, several times, because the network can fail for a moment."""
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        print("RUNPOD_POD_ID is not set")
        return False
    for k in range(TRIES):
        if k:
            time.sleep(WAIT_S)
        status, first = ask("/graphql", {"query": STOP, "variables": {"podId": pod}})
        if status == 200 and field(first, "podStop").get("id") == pod:
            print(f"Runpod is stopping pod {pod}: {field(first, 'podStop').get('desiredStatus')}")
            return True
        second, answer = ask(f"/v2/pods/{pod}/action", {"action": "stop"})
        if second in (200, 201, 202, 204):
            print(f"Runpod is stopping pod {pod}")
            return True
        print(f"try {k + 1} of {TRIES}: /graphql {status}: {str(first)[:160]}; /v2 {second}: {str(answer)[:160]}", flush=True)
    return False


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        why = why_not()
        print(why or "this pod can stop itself")
        sys.exit(1 if why else 0)
    sys.exit(0 if stop() else 1)
