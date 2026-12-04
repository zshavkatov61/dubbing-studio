"""Shared resources of the GPU host, so several jobs (and several steps of one job) run side by side without
overloading anything. A ledger file under DUBBING_BENCH_DIR/locks, guarded by flock, holds who uses how much:

  gpu  - GB of video memory, budget DUBBING_GPU_BUDGET_GB (40 of the A6000's 48; Demucs 22, voicing 10, ...)
  cpu  - CPU/RAM-heavy steps at once (mixing a long episode holds several GB of audio): DUBBING_CPU_SLOTS

(The LLM is not here: gpu/scripts/glm_client.py shares the key's 8 request slots between all runs.)

A holder that died (crash, kill, reboot) is dropped by its pid, so nothing stays reserved forever.
"""

import fcntl
import json
import os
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


def try_acquire(kind: str, amount: float, owner: str) -> bool:
    cap = capacity()[kind]
    amount = min(amount, cap)  # a step needing more than the budget runs alone
    with _ledger() as state:
        used = sum(h["amount"] for h in state if h["kind"] == kind)
        if used + amount > cap + 1e-9:
            return False
        state.append({"kind": kind, "amount": amount, "owner": owner, "pid": os.getpid(), "since": time.time()})
        return True


def release(kind: str, owner: str) -> None:
    with _ledger() as state:
        for i, h in enumerate(state):
            if h["kind"] == kind and h["owner"] == owner and h["pid"] == os.getpid():
                del state[i]
                break


def holders(kind: str | None = None) -> list:
    with _ledger() as state:
        return [h for h in state if kind is None or h["kind"] == kind]


def acquire(kind: str, amount: float, owner: str, on_wait=None, poll: float = 5.0) -> None:
    """Wait until the resource is free enough; on_wait(text) is called while waiting (status, heartbeat, cancel
    checks - it may raise to stop waiting)."""
    while not try_acquire(kind, amount, owner):
        if on_wait:
            busy = holders(kind)
            who = "; ".join(sorted({f"{h['owner'].split('/')[0]}: {h['owner'].split('/')[-1]}" for h in busy}))
            what = f"{amount:g} GB of GPU memory" if kind == "gpu" else "a CPU slot"
            on_wait(f"waiting for {what} - in use by {who or 'another job'}")
        time.sleep(poll)
