from django.contrib import admin
from django.utils.translation import gettext_lazy as _

from .models import Editor, Job, JobOutput, JobStep, LLMUsage


class JobStepInline(admin.TabularInline):
    model = JobStep
    extra = 0
    can_delete = False
    fields = ("order", "key", "title", "state", "started_at", "finished_at", "progress_done", "progress_total", "error")
    readonly_fields = fields


class JobOutputInline(admin.TabularInline):
    model = JobOutput
    extra = 0
    fields = ("kind", "lang", "file", "size")
    readonly_fields = fields


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = ("__str__", "owner", "src_lang", "targets", "state", "created_at", "finished_at")
    list_filter = ("state", "src_lang")
    search_fields = ("title", "source_url", "uid")
    readonly_fields = (
        "uid",
        "task_id",
        "work_dir",
        "media_seconds",
        "started_at",
        "finished_at",
        "created_at",
        "updated_at",
    )
    inlines = (JobStepInline, JobOutputInline)

    @admin.display(description=_("Target languages"))
    def targets(self, obj):
        return ", ".join(obj.target_langs)


@admin.register(LLMUsage)
class LLMUsageAdmin(admin.ModelAdmin):
    list_display = (
        "job_title",
        "step",
        "owner",
        "requests",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "created_at",
    )
    list_filter = ("step", "lang", "model", "owner")
    search_fields = ("job_title", "job_uid")
    date_hierarchy = "created_at"
    readonly_fields = [f.name for f in LLMUsage._meta.fields]

    def has_add_permission(self, request):
        return False


@admin.register(Editor)
class EditorAdmin(admin.ModelAdmin):
    list_display = ("job", "lang", "state", "revision", "dirty", "version", "updated_at")
    list_filter = ("state", "lang")
    search_fields = ("job__title", "job__uid")
    readonly_fields = ("job", "lang", "version", "created_at", "updated_at")
