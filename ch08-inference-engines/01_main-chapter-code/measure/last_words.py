#!/usr/bin/env python3
"""What a session says before its pod stops, kept where the stop cannot reach it.

  python3 last_words.py <the session's exit code>

On every ending it moves the pod's stop time to 10 minutes from now. When the session failed, or
finished with arms that failed, it also prints why and writes it into the pod's name.

A stopped pod's files cannot be read until a card is free again, and Runpod keeps no container
log after a stop. On 2026-12-24 the tab that copied the results closed 2 minutes before the
fourth start failed, and the line that said why stayed on the pod. So the pod sends it, and
waits for nobody: a stopped pod still has a name, and any later look at the account shows it.

The pod's own key makes both calls, to Runpod only. The stop time comes first, so the pod stops
even if everything after it breaks. Runpod's documentation says that call never restarts a pod.
It does not say so of the name, and one of its pages says that editing a running pod resets it.
So session.sh prints "stopping the pod" before it runs this: the pod's start command then starts
nothing again, and the stop time ends the pod. Without the first call's yes, the second is not made.
"""
import datetime
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
API = os.environ.get("STOP_API", "https://api.runpod.io")          # a test's own address
STOP_IN_MIN = 10            # past the wait for a last copy and every try of stop_pod.py
TAIL = 25                   # lines of the failed step's log
LENGTHS = (1_500, 500, 180, 60)     # Runpod gives no limit for a name: the longest it takes
MARK = " FAILED: "
MARK_FINISHED = " FINISHED, FAILED: "         # the session ran to its end, without these arms


def lines_of(path, n=TAIL):
    """A log's last lines, a progress bar as its last state only."""
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    kept = [line.rstrip("\r").rsplit("\r", 1)[-1].rstrip()[:400] for line in text.splitlines()]
    return [line for line in kept if line][-n:]


def failures(results):
    """[(step, why, its log's last lines)] for every arm that failed or never finished."""
    out = []
    for path in sorted(results.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for key, e in ((data.get("arms") or {}) if isinstance(data, dict) else {}).items():
            if e.get("ok"):
                continue
            why = str(e.get("error") or "it was running when the session ended")
            log = (e.get("start") or {}).get("log") or f"{path.stem}-{key}.log"
            out.append((f"{path.stem} {key}", why, lines_of(results / "logs" / log)))
    return out


def report(results):
    """(the short text for the name, the long one for the log)."""
    found = failures(results)
    if not found:               # it ended before run.py wrote a result: the newest log is the step
        logs = [p for p in (results / "logs").glob("*.log") if p.stat().st_size]
        for p in sorted(logs, key=lambda p: p.stat().st_mtime)[-1:]:
            tail = lines_of(p)
            found = [(p.stem, tail[-1], tail)]
    short = " | ".join(f"{step}: {why}" for step, why, _ in found) or "no result and no log"
    long = "\n".join(line for step, why, tail in found
                     for line in [f"--- {step}: {why}", *tail])
    return " ".join(short.split()), long or short


def patch(body):
    """The status Runpod answers to a change of this pod, or None when it was not reached."""
    pod, key = os.environ.get("RUNPOD_POD_ID", ""), os.environ.get("RUNPOD_API_KEY", "")
    req = urllib.request.Request(f"{API}/v2/pods/{pod}", data=None if body is None else
                                 json.dumps(body).encode(), method="PATCH" if body else "GET",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        e.close()
        return e.code, {}
    except (OSError, ValueError):
        return None, {}


def stop_soon():
    """Whether Runpod took a stop time 10 minutes from now, which ends the pod if nothing else does."""
    if not (os.environ.get("RUNPOD_POD_ID") and os.environ.get("RUNPOD_API_KEY")):
        print("not sent: this is no pod, or its key is missing")
        return False
    stop = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=STOP_IN_MIN)
    status, _ = patch({"stopAt": stop.strftime("%Y-%m-%dT%H:%M:%SZ")})
    if status != 200:
        print(f"not sent: Runpod answered {status} to the new stop time")
        return False
    print(f"the pod's stop time is now {STOP_IN_MIN} minutes away")
    return True


def send(short, mark):
    """Whether the pod's name now says what failed."""
    _, pod = patch(None)
    name = re.split(f"{MARK_FINISHED}|{MARK}", str(pod.get("name") or "aie-ch08"))[0]
    plain = re.sub(r"[^\x20-\x7e]", "?", short)
    for n in LENGTHS:
        status, _ = patch({"name": name + mark + plain[:n]})
        if status == 200:
            print(f"the pod's name now says why, in {min(n, len(plain))} characters")
            return True
        if status is None or status in (401, 403):
            break
    print(f"not sent: Runpod answered {status} to the new name")
    return False


def main(code=1, results=HERE / "results"):
    set_ = stop_soon()
    if code == 0 and not failures(results):
        print("the session finished and nothing in it failed")
        return 0 if set_ else 1
    short, long = report(results)
    key = os.environ.get("RUNPOD_API_KEY")
    if key:
        short, long = short.replace(key, "<the key>"), long.replace(key, "<the key>")
    print(f"{'what' if code == 0 else 'why the session'} failed:\n{long}", flush=True)
    return 0 if set_ and send(short, MARK_FINISHED if code == 0 else MARK) else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if sys.argv[1:] else 1))
