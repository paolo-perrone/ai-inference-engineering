"""The rented session's clock and price, kept on disk so every command shares one deadline.

The clock starts when the machine does: SESSION_START (seconds since 1970) in the
environment, or the first command that opens it. The session ends at 530 minutes or at
$6.10, whichever comes first. The price counts the card and the disk, because Runpod bills
$0.10 per GB a month for a running disk, about 1.4 cents an hour for 100 GB.

A Runpod pod that stops keeps its volume, mounted at /workspace, and loses everything else.
The session ends by stopping the pod, so nothing may be measured anywhere else.
"""
import json
import os
import pathlib
import sys
import time

MINUTES, COST = 530, 6.10
GPU_PER_HOUR, DISK_GB, DISK_PER_GB_MONTH = 0.69, 110, 0.10
HOURS_PER_MONTH = 730

VOLUME = "/workspace"
VOLUME_GB = 10              # the size it is created with; the results need 5
MOUNTED = os.path.ismount   # with no volume, /workspace is a folder on the disk that is lost

wall = time.time            # simulate.py replaces it


def lost_when_stopped(folder):
    """Why results in `folder` would not survive the pod's stop, or None when they would."""
    if not os.environ.get("RUNPOD_POD_ID"):
        return None                             # not a pod: nothing stops this machine
    folder, volume = pathlib.Path(folder).resolve(), pathlib.Path(VOLUME).resolve()
    if volume != folder and volume not in folder.parents:
        return f"{folder} is erased when the pod stops: put the repository under {VOLUME}"
    if not MOUNTED(VOLUME):
        return f"no volume disk is mounted at {VOLUME}, so it is erased when the pod stops"
    return None


def free_gb(folder):
    """GB free for the results in `folder`.

    A pod's volume shows the free space of the whole host, 142,089 GB for a volume of 10 GB on
    2026-12-24, so on a pod it is the volume's own size less what is already on it.
    """
    s = os.statvfs(folder)
    free = s.f_bavail * s.f_frsize / 1e9
    if not os.environ.get("RUNPOD_POD_ID"):
        return free
    used = 0
    for where, _, files in os.walk(VOLUME):
        for f in files:
            try:
                used += os.lstat(os.path.join(where, f)).st_blocks * 512
            except OSError:
                pass                            # it was deleted meanwhile
    return min(free, VOLUME_GB - used / 1e9)


class OutOfTime(BaseException):
    """The session's time is up. Not an Exception, so no measurement can swallow it."""


class Budget:
    def __init__(self, path=None, minutes=MINUTES, cost=COST, gpu=GPU_PER_HOUR, disk_gb=DISK_GB):
        self.per_hour = gpu + disk_gb * DISK_PER_GB_MONTH / HOURS_PER_MONTH
        self.minutes = min(minutes, cost / self.per_hour * 60)
        self.started = None
        if path is None:
            return                              # a dry run or a test: no deadline
        given = float(os.environ.get("SESSION_START") or 0)
        kept = (json.loads(path.read_text(encoding="utf-8"))["started_epoch"]
                if path.exists() else 0)
        # A later SESSION_START is a new machine working on the same results.
        self.started = max(given, kept) or wall()
        if self.started != kept:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"started_epoch": self.started}) + "\n", encoding="utf-8")

    def used(self):
        return 0.0 if self.started is None else wall() - self.started

    def left(self):
        """Seconds until the session has to end."""
        return float("inf") if self.started is None else self.minutes * 60 - self.used()

    def check(self, what, need=0):
        """Stop here when fewer than `need` seconds are left, before spending any of them."""
        if self.left() <= need:
            raise OutOfTime(f"{what} needs {need:.0f} s and the session has {max(0, self.left()):.0f}")

    def line(self):
        m = self.used() / 60
        return (f"{m:.0f} of {self.minutes:.0f} minutes used, "
                f"${m / 60 * self.per_hour:.2f} at ${self.per_hour:.3f} an hour with the disk")


if __name__ == "__main__":                      # session.sh asks before it does anything
    problem = lost_when_stopped(pathlib.Path(__file__).parent)
    if problem:
        sys.exit(f"refused: {problem}")
    print(int(Budget().minutes * 60))           # the session's limit, in seconds
