"""What the scheduled task "Basketball picks update" runs: run_basketball.bat, with the computer kept awake until it is
done, and up to two more tries when it fails (right after waking, the internet is often not back yet).

With --if-missed (the task "Basketball picks catch-up", every 20 minutes) it tries once more, and only when the last
11 AM or 5 PM update started but did not finish, for example because the computer went to sleep in the middle of it.
No update gets more than MOST tries, because each one uses about 3 of the month's 1,000 CollegeBasketballData calls.
The output of the newest try is in cache/basketball.log. No window opens.
"""
from __future__ import annotations

import ctypes
import msvcrt
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG, RUNS, LOCK = (HERE / "cache" / f"basketball{n}.log" for n in ("", "_runs", "_lock"))
TIMES, TRIES, MOST, WAIT = (11, 17), 3, 6, 120


def stay_awake():
    """Ask Windows not to sleep, and not to pause this program, until it ends."""
    class Reason(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("flags", wintypes.DWORD), ("text", wintypes.LPWSTR), ("rest", ctypes.c_void_p * 3)]
    k = ctypes.windll.kernel32
    k.PowerCreateRequest.restype = wintypes.HANDLE
    h = k.PowerCreateRequest(ctypes.byref(Reason(0, 1, "Updating the basketball picks")))
    for kind in (1, 3):                                 # system required, execution required
        k.PowerSetRequest(wintypes.HANDLE(h), kind)


def last_slot(now: datetime) -> datetime:
    """The newest 11 AM or 5 PM that has passed."""
    slots = [(now - timedelta(days=d)).replace(hour=h, minute=0, second=0, microsecond=0) for d in (0, 1) for h in TIMES]
    return max(s for s in slots if s <= now)


def note(word: str):
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {word}\n")


def so_far(slot: datetime) -> list[str]:
    """What happened since that 11 AM or 5 PM: started, finished or failed."""
    if not RUNS.exists():
        return []
    return [w for day, clock, w in (r.split() for r in RUNS.read_text(encoding="utf-8").splitlines()) if f"{day} {clock}" >= f"{slot:%Y-%m-%d %H:%M:%S}"]


def main() -> int:
    catch_up = "--if-missed" in sys.argv
    lock = open(LOCK, "w")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)       # let go by Windows when this program ends, however it ends
    except OSError:
        return 0                                        # an update is already running
    if catch_up and (not (seen := so_far(last_slot(datetime.now()))) or "finished" in seen):
        return 0
    stay_awake()
    for i in range(1 if catch_up else TRIES):
        if so_far(last_slot(datetime.now())).count("started") >= MOST:
            return 1
        if i:
            time.sleep(WAIT)
        note("started")
        with open(LOG, "w", encoding="utf-8") as log:
            code = subprocess.run(["cmd.exe", "/c", str(HERE / "run_basketball.bat")], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW).returncode
        note("failed" if code else "finished")
        if not code:
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
