"""WebSocket /ws/dubbing/: the studio page gets job changes pushed instead of polling.

Protocol (JSON):
  server → {"type": "jobs", "jobs": [...]}             on connect: the user's jobs (list form)
  server → {"type": "job", "job": {...}}               a job changed (list form)
  server → {"type": "detail", "job": {...}}            the watched job, full (steps, outputs)
  server → {"type": "deleted", "uid": "..."}
  server → {"type": "host", "host": {...} | null}       on connect and when the GPU host's disk numbers move
  client → {"watch": "<uid>"} / {"watch": null}         which job's detail to push
  client → {"edit": {"uid": "<uid>", "lang": "ru"}}     the editor page: which editor to push
  server → {"type": "editor", "editor": {...}}          that editor changed (a request started, spoke, finished)
Only logged-in users; a user sees their own jobs, staff see all (same rule as the REST API).
"""

from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncJsonWebsocketConsumer

from . import host
from .models import Editor, Job
from .realtime import HOST_GROUP, STAFF_GROUP, user_group
from .serializers import EditorSerializer, JobDetailSerializer, JobListSerializer


class JobsConsumer(AsyncJsonWebsocketConsumer):
    async def connect(self):
        user = self.scope.get("user")
        if not user or not user.is_authenticated:
            await self.close(code=4401)
            return
        self.user = user
        self.watch = None
        self.edit = None  # (job uid, language) of the editor this page has open
        self.my_groups = ([STAFF_GROUP] if user.is_staff else [user_group(user.pk)]) + [HOST_GROUP]
        for g in self.my_groups:
            await self.channel_layer.group_add(g, self.channel_name)
        await self.accept()
        await self.send_json({"type": "jobs", "jobs": await self.job_list()})
        await self.send_json({"type": "host", "host": await database_sync_to_async(host.current)()})

    async def disconnect(self, code):
        for g in getattr(self, "my_groups", []):
            await self.channel_layer.group_discard(g, self.channel_name)

    async def receive_json(self, content, **kwargs):
        if "watch" in content:
            uid = content.get("watch") or None
            self.watch = uid
            if uid:
                detail = await self.job_detail(uid)
                await self.send_json({"type": "detail", "job": detail} if detail else {"type": "deleted", "uid": uid})

        if "edit" in content:
            ed = content.get("edit") or {}
            self.edit = (str(ed.get("uid")), str(ed.get("lang"))) if ed.get("uid") else None
            if self.edit:
                data = await self.editor_data(*self.edit)
                if data:
                    await self.send_json({"type": "editor", "editor": data})

    async def editor_changed(self, event):
        if self.edit == (event["uid"], event["lang"]):
            data = await self.editor_data(*self.edit)
            if data:
                await self.send_json({"type": "editor", "editor": data})

    async def host_changed(self, event):
        await self.send_json({"type": "host", "host": event["host"]})

    async def job_changed(self, event):
        uid = event["uid"]
        if event.get("deleted"):
            await self.send_json({"type": "deleted", "uid": uid})
            return
        item = await self.job_item(uid)
        if item is None:
            return
        await self.send_json({"type": "job", "job": item})
        if uid == self.watch:
            detail = await self.job_detail(uid)
            if detail:
                await self.send_json({"type": "detail", "job": detail})

    # --- data (sync ORM in a thread) ---
    def _qs(self):
        qs = Job.objects.select_related("parent").prefetch_related("steps", "outputs", "llm_usage", "versions")
        return qs if self.user.is_staff else qs.filter(owner=self.user)

    @database_sync_to_async
    def job_list(self):
        return JobListSerializer(self._qs()[:50], many=True).data

    @database_sync_to_async
    def job_item(self, uid):
        job = self._qs().filter(uid=uid).first()
        return JobListSerializer(job).data if job else None

    @database_sync_to_async
    def editor_data(self, uid, lang):
        try:
            e = Editor.objects.select_related("job").filter(job__in=self._qs(), job__uid=uid, lang=lang).first()
        except Exception:  # malformed uid
            return None
        return EditorSerializer(e).data if e else None

    @database_sync_to_async
    def job_detail(self, uid):
        try:
            job = self._qs().filter(uid=uid).first()
        except Exception:  # malformed uid
            return None
        return JobDetailSerializer(job).data if job else None
