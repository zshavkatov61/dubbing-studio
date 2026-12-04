"""LLM usage accounting: recording a step's requests and tokens (from the pipeline's logs), totals and cost.

Cost: DUBBING_LLM_PRICE_PROMPT_PER_M / DUBBING_LLM_PRICE_COMPLETION_PER_M (price per 1M tokens, in
DUBBING_LLM_CURRENCY); both 0 = no cost shown. Reasoning tokens are part of the completion tokens (billed as such).
"""

import json
from pathlib import Path

from django.conf import settings

from .models import Job, LLMUsage

FIELDS = ("requests", "prompt_tokens", "completion_tokens", "reasoning_tokens")


def priced() -> bool:
    return bool(settings.DUBBING_LLM_PRICE_PROMPT_PER_M or settings.DUBBING_LLM_PRICE_COMPLETION_PER_M)


def cost(prompt_tokens: int, completion_tokens: int) -> float | None:
    if not priced():
        return None
    return round(
        prompt_tokens / 1e6 * settings.DUBBING_LLM_PRICE_PROMPT_PER_M
        + completion_tokens / 1e6 * settings.DUBBING_LLM_PRICE_COMPLETION_PER_M,
        4,
    )


def record(job: Job, step: str, *, lang: str = "", model: str = "", **numbers) -> LLMUsage:
    """Create or update the usage row of (job, step) - called while the step runs (live) and when it ends."""
    values = {k: int(numbers.get(k) or 0) for k in FIELDS}
    row, _ = LLMUsage.objects.update_or_create(
        job_uid=job.uid,
        step=step,
        defaults=dict(
            job=job,
            job_title=(job.title or job.source_url or "")[:300],
            job_media_seconds=job.media_seconds,
            owner_id=job.owner_id,
            lang=lang,
            model=model,
            **values,
        ),
    )
    return row


def _call_numbers(calls):
    out = dict.fromkeys(FIELDS, 0)
    for c in calls:
        if "tokens" not in c and "error" in c:  # a request that failed before answering
            out["requests"] += 1
            continue
        out["requests"] += 1
        out["prompt_tokens"] += int(c.get("prompt_tokens") or 0)
        out["completion_tokens"] += int(c.get("tokens") or 0)
        out["reasoning_tokens"] += int(c.get("reasoning_tokens") or 0)
    return out


def from_translation(log_path: Path, partial_path: Path | None = None) -> dict:
    """Numbers of a translation step: the final log when it exists, else the groups finished so far (partial file).
    Calls of groups redone after a resume are counted too - they were spent."""
    calls = []
    if partial_path and partial_path.exists():
        for row in partial_path.read_text().splitlines():
            calls += json.loads(row).get("calls", [])
    if log_path.exists():
        log = json.loads(log_path.read_text())
        final = log.get("call_log", [])
        if len(final) >= len(calls):  # the final log of a run that did not resume holds every call
            calls = final
    return _call_numbers(calls)


def from_cast(roles_log: Path) -> dict:
    out = dict.fromkeys(FIELDS, 0)
    if not roles_log.exists():
        return out
    for t in json.loads(roles_log.read_text()).get("tries", []) or []:
        if not t:
            continue
        u = t.get("usage") or {}
        out["requests"] += 1
        out["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        out["completion_tokens"] += int(u.get("completion_tokens") or 0)
        out["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    return out


def totals(rows) -> dict:
    t = {k: sum(getattr(r, k) if hasattr(r, k) else r[k] for r in rows) for k in FIELDS}
    t["cost"] = cost(t["prompt_tokens"], t["completion_tokens"])
    return t
