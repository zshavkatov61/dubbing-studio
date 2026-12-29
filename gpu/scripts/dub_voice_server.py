"""The voicing script run again and again in one process, so that the voice model and the hearing check stay in the
GPU's memory between the editor's requests (dub_warm.py).

2026-12-28, one line voiced again in the editor: 17 s in dub_episode_tts.py, of which 2 s was the line and 5.5 s the
imports and the weights - every time. Here the script's models are loaded by the first request and found loaded by
the next ones.

  dub_voice_server.py <socket> [--idle-min N]            (env: envs/omnivoice)

The editor's worker (backend/apps/dubbing/editing.py) starts it when a line is to be voiced and nothing answers on
the socket, and it stays: until the workers are restarted (make gpu-restart), until a job needs the GPU memory it
holds (resources.evict in the backend), or after N idle minutes when that is asked for. It leaves its starter at once
(a fork), so nobody has to wait for it or collect it.

One request at a time over a Unix socket, a JSON line each way:
  -> {"ping": true}                                       <- {"pid": <this process>}
  -> {"argv": ["<script>", "<argument>", ...], "log": "<file the output goes to>", "cwd": "...", "env": {...}}
  <- {"pid": <this process>}     at once: the caller can stop the run by stopping this process
  <- {"code": <exit code>}       when the script has ended
The script is read from disk every time, and so are the dub_*.py modules next to this file that it imports: a
`git pull` reaches the next request without a restart, as it reaches a script started by itself. What changes this
file or dub_warm.py needs the restart."""
import argparse
import contextlib
import gc
import json
import os
import runpy
import socket
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(req):
    """One run of a script, as if it had been started by itself: its arguments, folder and environment, its output
    (and that of the programs it starts) in the request's log -> its exit code."""
    out = os.open(req["log"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    sys.stdout.flush()
    sys.stderr.flush()
    was = os.dup(1), os.dup(2)
    os.dup2(out, 1)
    os.dup2(out, 2)
    os.close(out)
    env, cwd, argv, path = dict(os.environ), os.getcwd(), sys.argv, list(sys.path)
    code = 0
    try:
        os.environ.update({k: str(v) for k, v in (req.get("env") or {}).items()})
        os.chdir(req.get("cwd") or cwd)
        for name, mod in list(sys.modules.items()):                  # its helpers are read again, as the script is
            at = getattr(mod, "__file__", None)
            if name not in ("dub_warm", "__main__") and at and Path(at).resolve().parent == HERE:
                del sys.modules[name]
        sys.argv = [str(a) for a in req["argv"]]
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as e:                                          # the script's own way to stop
        code = e.code if isinstance(e.code, int) else 0 if e.code is None else 1
        if code and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(was[0], 1)
        os.dup2(was[1], 2)
        os.close(was[0])
        os.close(was[1])
        os.environ.clear()
        os.environ.update(env)
        os.chdir(cwd)
        sys.argv, sys.path[:] = argv, path
        gc.collect()                                                 # what the run held goes back: all but the kept
        with contextlib.suppress(Exception):
            sys.modules["torch"].cuda.empty_cache()
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("socket")
    ap.add_argument("--idle-min", type=float, default=0.0,
                    help="leave after so many minutes without a request (0: never)")
    args = ap.parse_args()
    if os.fork() > 0:                                                # the starter goes on: this one is nobody's child
        os._exit(0)
    os.setsid()
    sys.path.insert(0, str(HERE))
    import dub_warm

    dub_warm.KEPT = {}
    with contextlib.suppress(FileNotFoundError):
        os.unlink(args.socket)
    Path(args.socket).parent.mkdir(parents=True, exist_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    os.chmod(args.socket, 0o600)
    srv.listen(8)
    srv.settimeout(args.idle_min * 60 if args.idle_min > 0 else None)

    def say(text):
        print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), text, flush=True)

    say(f"the voice model's process {os.getpid()} is listening on {args.socket}")
    while True:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            say(f"no request for {args.idle_min:g} min: leaving")
            break
        with conn:
            try:
                req = json.loads(conn.makefile("r").readline() or "{}")
                conn.sendall((json.dumps({"pid": os.getpid()}) + "\n").encode())
                if not req.get("argv"):
                    continue
                t = time.time()
                code = run(req)
                say(f"{Path(req['argv'][0]).name} {' '.join(map(str, req['argv'][1:]))[-90:]}: exit {code} in "
                    f"{time.time() - t:.1f} s; kept: {', '.join(sorted(dub_warm.KEPT)) or 'nothing'}")
                conn.sendall((json.dumps({"code": code}) + "\n").encode())
            except (OSError, ValueError) as e:                       # the caller went away, or it was not a request
                say(f"a request was dropped: {type(e).__name__}: {e}")
    with contextlib.suppress(FileNotFoundError):
        os.unlink(args.socket)


if __name__ == "__main__":
    main()
