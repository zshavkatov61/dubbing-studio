"""Client for the shared GLM server (OpenAI-compatible) that enforces the server's rules:
  - at most 8 parallel requests per key (the caller's thread pool size is checked here);
  - runs above 100 requests need prior agreement with the administrator -> refuse without approved=True;
    large runs in the evening / at night;
  - on 429/502/503/504 or a network timeout: pause 5, 10 s, at most 3 attempts; other errors are not retried;
  - client timeout: GLM_TIMEOUT seconds (default 300, the shared rule). 2026-12-04: the administrator allowed
    answers of any length for the current key -> the studio sets GLM_TIMEOUT=3600 (a safety net against dead
    connections, not a limit on the answer); one run at a time from this key (lock file);
  - request starts spaced by min_interval (non-reasoning replies come in ~1 s and otherwise hit 429).
Streaming (GLM_STREAM=1, default): the answer arrives as server-sent events, so
  - a stalled server is noticed after GLM_IDLE_TIMEOUT s without a chunk (default 120) and the request is retried,
    instead of waiting out the whole timeout;
  - progress is visible while the model writes (GLM.live: tokens so far per request, reasoning or answering);
  - stopping a job closes the stream and the server stops generating (frees its slot on the shared server).
The result has the same shape as a non-streamed reply (choices[0].message.content / reasoning_content, usage).
Server notes: `enable_thinking: false` is ignored; `reasoning_effort: "low"` switches the reasoning off.
URL and key are read from ~/stt_bench/.secrets/llm_url, llm_key (chmod 600) - never from code or the command line."""
import fcntl
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SEC = Path.home() / "stt_bench/.secrets"
RETRY_HTTP = {429, 502, 503, 504}
# Client timeout per request (seconds). The shared rule is <= 300 s; a key allowed answers of any length sets
# GLM_TIMEOUT higher (the studio: 3600). Read when a request is sent, so a caller can set it in its environment.
def timeout_s() -> float:
    return float(os.environ.get("GLM_TIMEOUT", "300"))


def streaming() -> bool:
    return os.environ.get("GLM_STREAM", "1") != "0"


def idle_timeout_s() -> float:
    return float(os.environ.get("GLM_IDLE_TIMEOUT", "120"))


class StreamStalled(TimeoutError):
    """No chunk for GLM_IDLE_TIMEOUT s (or the whole answer took longer than GLM_TIMEOUT)."""


def read_stream(resp, on_chunk=None, total_limit=None):
    """Assemble an OpenAI-style SSE stream into the non-streamed reply shape."""
    content, reasoning, finish, usage, n = [], [], None, None, 0
    t0 = time.monotonic()
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if ev.get("error"):
            raise RuntimeError(f"GLM stream error: {ev['error']}")
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                content.append(d["content"])
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                reasoning.append(rc)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        n += 1
        if on_chunk:
            on_chunk(n, bool(content))
        if total_limit and time.monotonic() - t0 > total_limit:
            raise StreamStalled(f"answer still streaming after {total_limit:.0f} s")
    msg = {"role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning)}
    if usage is None:  # server sent no usage: one chunk is about one token
        usage = {"completion_tokens": n, "estimated": True}
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": usage}


class GLM:
    def __init__(self, model, workers, n_jobs, approved=False, min_interval=2.0, extra=None, temperature=0.4,
                 max_tokens=12000):
        if not 1 <= workers <= 8:
            raise SystemExit("GLM rules: at most 8 parallel requests per key")
        if n_jobs > 100 and not approved:
            raise SystemExit(f"GLM rules: this run needs {n_jobs}-{3 * n_jobs} requests (> 100). Agree volume, start "
                             f"time and duration with the administrator first (large runs in the evening / at night), "
                             f"then add --approved.")
        self._lockf = open(SEC / "glm.lock", "w")
        wait = float(os.environ.get("GLM_WAIT_LOCK", "0"))   # seconds to wait for another run (studio jobs: hours)
        t_end, told = time.time() + wait, False
        while True:
            try:
                fcntl.flock(self._lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() >= t_end:
                    raise SystemExit("another GLM run is in progress")
                if not told:
                    print("another GLM run is in progress - waiting for it to finish", flush=True)
                    told = True
                time.sleep(10)
        self.url = (SEC / "llm_url").read_text().strip().rstrip("/") + "/chat/completions"
        self._key = (SEC / "llm_key").read_text().strip()
        self.model, self.min_interval, self.extra = model, min_interval, dict(extra or {})
        self.params = dict(temperature=temperature, max_tokens=max_tokens, **self.extra)
        self.requests = 0
        self._pace = threading.Lock()
        self._last = 0.0
        self.live = {}                                   # request id -> {"tokens": n, "answering": bool, "since": t}
        self._live_lock = threading.Lock()
        self._next_id = 0

    def live_summary(self):
        """'3 requests streaming, 21 400 tokens so far (2 reasoning, 1 answering)' or None."""
        with self._live_lock:
            items = list(self.live.values())
        if not items:
            return None
        ans = sum(1 for x in items if x["answering"])
        tok = sum(x["tokens"] for x in items)
        longest = max(time.monotonic() - x["since"] for x in items)
        return (f"{len(items)} request(s) streaming: {tok:,} tokens so far ({len(items) - ans} reasoning, "
                f"{ans} answering), longest {longest:.0f} s").replace(",", " ")

    def _wait_turn(self):
        with self._pace:                                 # space out request starts across all worker threads
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1

    def chat(self, messages, retry_timeout=True, **override):
        """override: per-request params (e.g. max_tokens). retry_timeout=False: a non-streamed request that hit the
        timeout is not sent again (the caller splits the work instead); a stalled stream is always retried."""
        stream = streaming()
        params = {**self.params, **override}
        if stream:
            params.update(stream=True, stream_options={"include_usage": True})
        body = json.dumps(dict(model=self.model, messages=messages, **params)).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Authorization": f"Bearer {self._key}",
                                                                    "Content-Type": "application/json"})
        for k in range(3):                               # at most 3 attempts; pauses 5, 10 s
            self._wait_turn()
            rid = None
            try:
                if not stream:
                    with urllib.request.urlopen(req, timeout=timeout_s()) as r:
                        return json.loads(r.read())
                with self._live_lock:
                    rid, self._next_id = self._next_id, self._next_id + 1
                    self.live[rid] = {"tokens": 0, "answering": False, "since": time.monotonic()}

                def on_chunk(n, answering, rid=rid):
                    self.live[rid].update(tokens=n, answering=answering)

                # socket timeout = the longest silence between chunks; the whole answer is capped by GLM_TIMEOUT
                with urllib.request.urlopen(req, timeout=idle_timeout_s()) as r:
                    return read_stream(r, on_chunk, total_limit=timeout_s())
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_HTTP or k == 2:
                    raise
            except (urllib.error.URLError, TimeoutError) as e:
                timed_out = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
                if k == 2 or (timed_out and not retry_timeout and not stream):
                    raise
            finally:
                if rid is not None:
                    with self._live_lock:
                        self.live.pop(rid, None)
            time.sleep(5 * 2 ** k)


class LocalLLM:
    """Same interface as GLM for a local OpenAI-compatible server (e.g. vLLM on this machine): no shared-server rules,
    no key, no pacing; up to 3 attempts on connection errors."""

    def __init__(self, url, model, extra=None, temperature=0.4, max_tokens=6000):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.extra = model, dict(extra or {})
        self.params = dict(temperature=temperature, max_tokens=max_tokens, **self.extra)
        self.requests = 0
        self._count = threading.Lock()

    def chat(self, messages, retry_timeout=True, **override):
        body = json.dumps(dict(model=self.model, messages=messages, **{**self.params, **override})).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        for k in range(3):
            with self._count:
                self.requests += 1
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return json.loads(r.read())
            except (urllib.error.URLError, TimeoutError):
                if k == 2:
                    raise
                time.sleep(5)


def make_client(args, n_jobs):
    """GLM (rules enforced) unless --url points to a local server."""
    extra = json.loads(args.extra) if args.extra else None
    if getattr(args, "url", ""):
        return LocalLLM(args.url, args.model, extra=extra, max_tokens=args.max_tokens or 6000)
    return GLM(args.model, args.workers, n_jobs, approved=args.approved, min_interval=args.min_interval, extra=extra,
               max_tokens=args.max_tokens or 12000)


def reply_json(msg, key):
    """The JSON field `key` from a chat reply (GLM puts the answer in content; reasoning is separate)."""
    import re
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S)
    mm = re.search(r"\{.*\}", content, re.S)
    if mm:
        try:
            return json.loads(mm.group(0))[key].strip()
        except Exception:
            pass
    return content.strip().strip('"')
