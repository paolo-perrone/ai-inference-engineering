"""The rented session's clock and price, kept on disk so every command shares one deadline.

The clock starts when the machine does: SESSION_START (seconds since 1970) in the
environment, or the first command that opens it. The session ends at 530 minutes or at
$6.10, whichever comes first. The price counts the card and the disk, because Runpod bills
$0.10 per GB a month for a running disk, about 1.4 cents an hour for 100 GB.
"""
import json
import os
import time

MINUTES, COST = 530, 6.10
GPU_PER_HOUR, DISK_GB, DISK_PER_GB_MONTH = 0.69, 110, 0.10
HOURS_PER_MONTH = 730

wall = time.time            # simulate.py replaces it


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
