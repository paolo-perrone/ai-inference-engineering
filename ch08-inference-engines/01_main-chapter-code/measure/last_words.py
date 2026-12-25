#!/usr/bin/env python3
"""What a failed session says before its pod stops, kept where the stop cannot reach it.

  python3 last_words.py         print why the session failed, and write it into the pod's name

A stopped pod's files cannot be read until a card is free again, and Runpod keeps no container
log after a stop. On 2026-12-24 the tab that copied the results closed 2 minutes before the
fourth start failed, and the line that said why stayed on the pod. So the pod sends it, and
waits for nobody: a stopped pod still has a name, and any later look at the account shows it.

The pod's own key makes both calls, to Runpod only. The first moves the pod's stop time to 10
minutes from now, so the pod stops even if everything after this line breaks. Runpod's
documentation says that call never restarts a pod, and does not list the name among the edits
that do. Without the first call's yes, the second is not made.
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


def send(short):
    """Whether the pod's name now says why the session failed."""
    if not (os.environ.get("RUNPOD_POD_ID") and os.environ.get("RUNPOD_API_KEY")):
        print("not sent: this is no pod, or its key is missing")
        return False
    stop = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=STOP_IN_MIN)
    status, _ = patch({"stopAt": stop.strftime("%Y-%m-%dT%H:%M:%SZ")})
    if status != 200:
        print(f"not sent: Runpod answered {status} to the new stop time")
        return False
    _, pod = patch(None)
    name = str(pod.get("name") or "aie-ch08").split(MARK)[0]
    plain = re.sub(r"[^\x20-\x7e]", "?", short)
    for n in LENGTHS:
        status, _ = patch({"name": name + MARK + plain[:n]})
        if status == 200:
            print(f"the pod's name now says why, in {min(n, len(plain))} characters")
            return True
        if status is None or status in (401, 403):
            break
    print(f"not sent: Runpod answered {status} to the new name")
    return False


def main(results=HERE / "results"):
    short, long = report(results)
    key = os.environ.get("RUNPOD_API_KEY")
    if key:
        short, long = short.replace(key, "<the key>"), long.replace(key, "<the key>")
    print(f"why the session failed:\n{long}", flush=True)
    return 0 if send(short) else 1


if __name__ == "__main__":
    sys.exit(main())
