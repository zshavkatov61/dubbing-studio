"""Shared resources of the GPU host, so several jobs (and several steps of one job) run side by side without
overloading anything. A ledger file under DUBBING_BENCH_DIR/locks, guarded by flock, holds who uses how much:

  gpu  - GB of video memory, budget DUBBING_GPU_BUDGET_GB (40 of the A6000's 48; Demucs 22, voicing 10, ...)
  cpu  - CPU/RAM-heavy steps at once (mixing a long episode holds several GB of audio): DUBBING_CPU_SLOTS

(The LLM is not here: gpu/scripts/glm_client.py shares the key's 8 request slots between all runs.)

A holder that died (crash, kill, reboot) is dropped by its pid, so nothing stays reserved forever.

One holder only keeps something ready: the process with the editor's voice model (editing.py). It is in the ledger so
that its memory is counted, and it is `evictable`: when somebody cannot get what he needs and nobody is using that
process (no holder says `uses`: its pid), it is told to leave - the next line voiced in the editor loads the model
again.
"""

import contextlib
import fcntl
import json
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path

from django.conf import settings


def capacity() -> dict:
    return {"gpu": float(settings.DUBBING_GPU_BUDGET_GB), "cpu": float(settings.DUBBING_CPU_SLOTS)}


def _dir() -> Path:
    d = Path(settings.DUBBING_BENCH_DIR).expanduser() / "locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _ledger():
    d = _dir()
    with open(d / "resources.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = d / "resources.json"
        try:
            state = json.loads(path.read_text()) if path.exists() else []
        except ValueError:
            state = []
        state = [h for h in state if _alive(h["pid"])]  # holders that died release automatically
        yield state
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)


def try_acquire(kind: str, amount: float, owner: str, uses: int | None = None) -> bool:
    cap = capacity()[kind]
    amount = min(amount, cap)  # a step needing more than the budget runs alone
    with _ledger() as state:
        used = sum(h["amount"] for h in state if h["kind"] == kind)
        if used + amount > cap + 1e-9:
            return False
        held = {"kind": kind, "amount": amount, "owner": owner, "pid": os.getpid(), "since": time.time()}
        state.append({**held, "uses": uses} if uses else held)
        return True


def hold(kind: str, amount: float, owner: str, pid: int, evictable: bool = False) -> bool:
    """Count what another process holds (it is dropped when that process is gone); True: counted, now or before."""
    with _ledger() as state:
        if any(h["kind"] == kind and h["owner"] == owner and h["pid"] == pid for h in state):
            return True
        if sum(h["amount"] for h in state if h["kind"] == kind) + amount > capacity()[kind] + 1e-9:
            return False
        state.append(
            {"kind": kind, "amount": amount, "owner": owner, "pid": pid, "since": time.time(), "evictable": evictable}
        )
        return True


def evict(kind: str, wait: float = 10.0) -> bool:
    """Tell the holders that only keep something ready, and that nobody is using, to leave; True: one was told (and
    is gone, or `wait` seconds have passed)."""
    with _ledger() as state:
        busy = {h.get("uses") for h in state}
        going = [h["pid"] for h in state if h["kind"] == kind and h.get("evictable") and h["pid"] not in busy]
    for pid in going:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGTERM)
    until = time.monotonic() + wait
    while going and any(_alive(pid) for pid in going) and time.monotonic() < until:
        time.sleep(0.2)
    return bool(going)


def release(kind: str, owner: str) -> None:
    with _ledger() as state:
        for i, h in enumerate(state):
            if h["kind"] == kind and h["owner"] == owner and h["pid"] == os.getpid():
                del state[i]
                break


def holders(kind: str | None = None) -> list:
    with _ledger() as state:
        return [h for h in state if kind is None or h["kind"] == kind]


def acquire(kind: str, amount: float, owner: str, on_wait=None, poll: float = 5.0, uses: int | None = None) -> None:
    """Wait until the resource is free enough; on_wait(text) is called while waiting (status, heartbeat, cancel
    checks - it may raise to stop waiting). `uses`: the pid of a holder this one works through (it is not asked to
    leave meanwhile, and not for this one's sake)."""
    while not try_acquire(kind, amount, owner, uses):
        if not uses and evict(kind):  # what was only kept ready makes room
            continue
        if on_wait:
            busy = holders(kind)
            who = "; ".join(sorted({f"{h['owner'].split('/')[0]}: {h['owner'].split('/')[-1]}" for h in busy}))
            what = f"{amount:g} GB of GPU memory" if kind == "gpu" else "a CPU slot"
            on_wait(f"waiting for {what} - in use by {who or 'another job'}")
        time.sleep(poll)
