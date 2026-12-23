"""Client for the shared GLM server (OpenAI-compatible) that enforces the server's rules:
  - at most 8 parallel requests per key - across ALL runs on this host: every request takes one of the key's 8 slots
    (a ledger file under flock; holders that died are dropped by pid). The slots of all keys are one pool that the
    runs (languages, jobs) divide, see Shares below;
  - runs above 100 requests need prior agreement with the administrator -> refuse without approved=True;
    large runs in the evening / at night;
  - on 429/502/503/504 or a network timeout: pause 5, 10 s, at most 3 attempts; other errors are not retried;
  - client timeout: GLM_TIMEOUT seconds (default 300, the shared rule). 2026-12-04: the administrator allowed
    answers of any length for the current key -> the studio sets GLM_TIMEOUT=3600 (a safety net against dead
    connections, not a limit on the answer);
  - request starts spaced by min_interval on each key (non-reasoning replies come in ~1 s and otherwise hit 429).
Shares (2026-12-23, the user's rule): 3 keys = 24 requests at once; one translation uses all 24, two 12 each, three 8,
four 6. GLM_WEIGHT (default 1) is a run's part against the others: the studio's sliders, 1.5 and 0.5 = 18 and 6. A free
slot goes to the waiting run that is furthest below its part; what a run does not need the others use, so nothing idles.
A run that starts later gets its part as the requests in flight end.
Keys: GLM_KEYS (comma-separated, the GPU worker takes it from the repo's .env) - any number; else the key file. A
request goes on the key with the fewest in flight. A key that gets no answer (timeout / no connection) or is refused
(401/403/429) is set aside for BLOCK_S seconds; the runs divide the slots of the keys left. Keys are never printed -
only their number ("key 2/3").
Streaming (GLM_STREAM=1, default): the answer arrives as server-sent events, so
  - a stalled server is noticed after GLM_IDLE_TIMEOUT s without a chunk (default 120) and the request is retried,
    instead of waiting out the whole timeout;
  - progress is visible while the model writes (GLM.live: tokens so far per request, reasoning or answering);
  - stopping a job closes the stream and the server stops generating (frees its slot on the shared server).
The result has the same shape as a non-streamed reply (choices[0].message.content / reasoning_content, usage).
Server notes: `enable_thinking: false` is ignored; `reasoning_effort: "low"` switches the reasoning off.
URL is read from ~/stt_bench/.secrets/llm_url; the key from GLM_KEYS or ~/stt_bench/.secrets/llm_key (chmod 600) -
never from code or the command line."""
import collections
import fcntl
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

SEC = Path.home() / "stt_bench/.secrets"
RETRY_HTTP = {429, 502, 503, 504}
NEXT_KEY_HTTP = {401, 403, 429}                          # refused for this key: another key may pass
MAX_PARALLEL = 8                                         # per key, the shared rule
BLOCK_S = {401: 600, 403: 600, 429: 60}                  # how long a key that failed is set aside
BLOCK_NO_ANSWER_S = 120


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Slots:
    """The request slots of all keys, shared by every process on this host (file ledger under flock). One instance =
    one run (a language of a job) with its weight."""

    def __init__(self, folder=SEC, size=MAX_PARALLEL, weight=None):
        self.lock_path, self.path, self.size = folder / "glm_slots.lock", folder / "glm_shares.json", size
        self.run = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.weight = max(0.01, float(weight or os.environ.get("GLM_WEIGHT") or 1))
        self._turn = threading.Lock()                    # one thread of the run queues in the ledger, the rest here

    def _edit(self, fn):
        with open(self.lock_path, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                st = json.loads(self.path.read_text()) if self.path.exists() else {}
            except ValueError:
                st = {}
            st = {**{k: [h for h in st.get(k, []) if _alive(h["pid"])] for k in ("inflight", "waiting")},
                  "starts": st.get("starts", {}), "blocked": st.get("blocked", {})}
            out = fn(st)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(st))
            os.replace(tmp, self.path)
            return out

    def acquire(self, rid, priority, min_interval=0.0, poll=0.5, n_keys=1):
        """Blocks until this request may start; returns (the seconds it waited, the key to use)."""
        me = {"pid": os.getpid(), "run": self.run, "id": rid, "weight": self.weight, "prio": priority,
              "ts": time.time()}
        t0 = time.monotonic()

        def others(st):
            return [h for h in st["waiting"] if h["run"] != self.run]

        def take(st):
            st["waiting"], now = [*others(st), me], time.time()
            held = collections.Counter(h["run"] for h in st["inflight"])
            # a run with nothing in flight first (a small part still moves), then the one furthest below its part
            first = min(st["waiting"], key=lambda h: (held[h["run"]] > 0, (held[h["run"]] + 1) / h["weight"],
                                                      h["prio"], h["ts"]))
            if first["run"] != self.run:
                return None
            until = [st["blocked"].get(str(k), 0) for k in range(n_keys)]
            # all set aside: the one that comes back first
            usable = [k for k in range(n_keys) if until[k] <= now] or [min(range(n_keys), key=lambda k: until[k])]
            load = collections.Counter(h["key"] for h in st["inflight"])
            free = [k for k in usable if load[k] < self.size and now - st["starts"].get(str(k), 0.0) >= min_interval]
            if not free:
                return None
            key = min(free, key=lambda k: load[k])
            st["waiting"] = others(st)
            st["inflight"].append({"pid": me["pid"], "run": self.run, "id": rid, "since": now, "key": key})
            st["starts"][str(key)] = now
            return key

        with self._turn:
            try:
                while (key := self._edit(take)) is None:
                    time.sleep(poll)
            except BaseException:
                self._edit(lambda st: st.update(waiting=others(st)))
                raise
        return time.monotonic() - t0, key

    def release(self, rid):
        self._edit(lambda st: st.update(
            inflight=[h for h in st["inflight"] if not (h["id"] == rid and h["run"] == self.run)]))

    def snapshot(self):
        return self._edit(lambda st: (len(st["inflight"]), len(st["waiting"])))

    def block(self, failed, seconds):
        """Key `failed` did not work: set it aside for every run."""
        self._edit(lambda st: st["blocked"].update(
            {str(failed): max(st["blocked"].get(str(failed), 0), time.time() + seconds)}))


def load_keys():
    """GLM_KEYS="k1,k2,..." (the .env the GPU worker reads), else the key file."""
    keys = [k.strip() for k in os.environ.get("GLM_KEYS", "").split(",") if k.strip()]
    return keys or [(SEC / "llm_key").read_text().strip()]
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
        self._keys = load_keys()
        if not 1 <= workers <= MAX_PARALLEL * len(self._keys):
            raise SystemExit(f"GLM rules: at most {MAX_PARALLEL} parallel requests per key ({len(self._keys)} keys)")
        if n_jobs > 100 and not approved:
            raise SystemExit(f"GLM rules: this run needs {n_jobs}-{3 * n_jobs} requests (> 100). Agree volume, start "
                             f"time and duration with the administrator first (large runs in the evening / at night), "
                             f"then add --approved.")
        self.slots = Slots()
        # lower = earlier turn for a free slot; a run without one queues behind runs that started before it
        self.priority = float(os.environ.get("GLM_PRIORITY") or time.time())
        self._tls = threading.local()                    # per worker thread: seconds the last chat() queued
        self._waits = {}                                 # request slot id -> when it started waiting
        self.url = (SEC / "llm_url").read_text().strip().rstrip("/") + "/chat/completions"
        self.model, self.min_interval, self.extra = model, min_interval, dict(extra or {})
        self.params = dict(temperature=temperature, max_tokens=max_tokens, **self.extra)
        self.requests = 0
        self.live = {}                     # request id -> {"tokens": n, "answering": bool, "replied": bool, "since": t}
        self._live_lock = threading.Lock()
        self._next_id = 0

    def live_summary(self):
        """'3 request(s) streaming: 21 400 tokens so far (2 reasoning, 1 answering), longest 40 s' or None.
        A request the server has not replied to at all (no response yet) is not "streaming": with the server
        unreachable (2026-12-12) every request read "streaming: 0 tokens so far" and the step looked hung."""
        with self._live_lock:
            items = list(self.live.values())
            # the 2 s spacing between request starts is not "waiting for a slot": only waits longer than 5 s count
            waiting = sum(1 for t in self._waits.values() if time.monotonic() - t > 5)
        if not items and not waiting:
            return None
        now = time.monotonic()
        live = [x for x in items if x["replied"]]
        silent = [x for x in items if not x["replied"]]
        parts = []
        if live:
            ans = sum(1 for x in live if x["answering"])
            tok = sum(x["tokens"] for x in live)
            tokens = f"{tok:,}".replace(",", " ")
            parts.append(f"{len(live)} request(s) streaming: {tokens} tokens so far ({len(live) - ans} reasoning, "
                         f"{ans} answering), longest {max(now - x['since'] for x in live):.0f} s")
        if silent:
            parts.append(f"{len(silent)} request(s) sent, no reply from the GLM server yet "
                         f"(longest {max(now - x['since'] for x in silent):.0f} s)")
        if waiting:
            parts.append(f"{waiting} waiting for their turn (the slots are shared with the other translations)")
        return "; ".join(parts)

    def queued_s(self):
        """Seconds the calling thread's last chat() waited for a slot (not part of the model's time)."""
        return getattr(self._tls, "queued", 0.0)

    def _take_slot(self, rid):
        with self._live_lock:
            self._waits[rid] = time.monotonic()
        try:
            waited, key = self.slots.acquire(rid, self.priority, self.min_interval, n_keys=len(self._keys))
        finally:
            with self._live_lock:
                self._waits.pop(rid, None)
        self._tls.queued = getattr(self._tls, "queued", 0.0) + waited
        with self._live_lock:
            self.requests += 1
        return key

    def chat(self, messages, retry_timeout=True, **override):
        """override: per-request params (e.g. max_tokens). retry_timeout=False: a non-streamed request that hit the
        timeout is not sent again (the caller splits the work instead); a stalled stream is always retried."""
        stream = streaming()
        params = {**self.params, **override}
        if stream:
            params.update(stream=True, stream_options={"include_usage": True})
        body = json.dumps(dict(model=self.model, messages=messages, **params)).encode()
        n_keys = len(self._keys)
        self._tls.queued = 0.0
        for k in range(3):                               # at most 3 attempts; pauses 5, 10 s
            with self._live_lock:
                rid, self._next_id = self._next_id, self._next_id + 1
            slot = f"{threading.get_ident()}-{rid}"
            ki = self._take_slot(slot)
            req = urllib.request.Request(self.url, data=body, headers={"Authorization": f"Bearer {self._keys[ki]}",
                                                                        "Content-Type": "application/json"})
            try:
                if not stream:
                    with urllib.request.urlopen(req, timeout=timeout_s()) as r:
                        return json.loads(r.read())
                with self._live_lock:
                    self.live[rid] = {"tokens": 0, "answering": False, "replied": False, "since": time.monotonic()}

                def on_chunk(n, answering, rid=rid):
                    self.live[rid].update(tokens=n, answering=answering)

                # socket timeout = the longest silence between chunks; the whole answer is capped by GLM_TIMEOUT
                with urllib.request.urlopen(req, timeout=idle_timeout_s()) as r:
                    self.live[rid]["replied"] = True     # the server answered (headers); tokens may still be queued
                    return read_stream(r, on_chunk, total_limit=timeout_s())
            except urllib.error.HTTPError as e:
                if e.code in NEXT_KEY_HTTP:
                    self._next_key(ki, n_keys, f"HTTP {e.code}", BLOCK_S[e.code])
                if k == 2 or (e.code not in RETRY_HTTP and not (e.code in NEXT_KEY_HTTP and n_keys > 1)):
                    raise
            except (urllib.error.URLError, TimeoutError) as e:
                timed_out = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
                self._next_key(ki, n_keys, "no answer" if timed_out else f"no connection ({getattr(e, 'reason', e)})")
                if k == 2 or (timed_out and not retry_timeout and not stream):
                    raise
            finally:
                self.slots.release(slot)
                with self._live_lock:
                    self.live.pop(rid, None)
            time.sleep(5 * 2 ** k)

    def _next_key(self, failed, n, why, seconds=BLOCK_NO_ANSWER_S):
        if n > 1:
            self.slots.block(failed, seconds)
            print(f"  GLM key {failed + 1}/{n}: {why} -> set aside for {seconds} s, the other keys go on", flush=True)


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
