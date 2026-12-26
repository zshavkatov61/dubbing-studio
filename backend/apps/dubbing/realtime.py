"""Live job updates: whoever changes a job (the API, the GPU runner, the watchdog) calls notify(); the WebSocket
consumers of the job's owner and of staff re-read the job and push it to their pages (consumers.py).

A notification is a tiny "job changed" message through the channel layer (Redis db 2). It must never break the
caller: the pipeline goes on even if Redis is briefly unavailable - the page then catches up on its next update.
"""

import structlog
from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer

log = structlog.get_logger(__name__)

STAFF_GROUP = "dubbing_staff"


def user_group(user_id) -> str:
    return f"dubbing_user_{user_id}"


HOST_GROUP = "dubbing_host"  # every studio page: the GPU host's disk numbers (host.py)


def notify_host(stats: dict) -> None:
    layer = get_channel_layer()
    if layer is None:
        return
    try:
        async_to_sync(layer.group_send)(HOST_GROUP, {"type": "host.changed", "host": stats})
    except Exception as e:  # never let a notification break the reporter
        log.warning("dubbing_notify_failed", group=HOST_GROUP, error=str(e)[:200])


def notify(job, deleted: bool = False) -> None:
    layer = get_channel_layer()
    if layer is None:
        return
    msg = {"type": "job.changed", "uid": str(job.uid), "deleted": deleted}
    groups = [STAFF_GROUP] + ([user_group(job.owner_id)] if job.owner_id else [])
    for group in groups:
        try:
            async_to_sync(layer.group_send)(group, msg)
        except Exception as e:  # never let a notification break the pipeline or a request
            log.warning("dubbing_notify_failed", group=group, error=str(e)[:200])


def notify_editor(editor) -> None:
    """An editor changed (a request started, said something, finished; the changes were saved in another tab): the
    pages that have it open re-read it."""
    layer = get_channel_layer()
    if layer is None:
        return
    job = editor.job
    msg = {"type": "editor.changed", "uid": str(job.uid), "lang": editor.lang}
    for group in [STAFF_GROUP] + ([user_group(job.owner_id)] if job.owner_id else []):
        try:
            async_to_sync(layer.group_send)(group, msg)
        except Exception as e:  # never let a notification break a request of the editor
            log.warning("dubbing_notify_failed", group=group, error=str(e)[:200])
