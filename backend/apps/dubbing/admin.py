from django.contrib import admin
from django.utils.translation import gettext_lazy as _

from .models import Job, JobOutput, JobStep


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
    readonly_fields = ("uid", "task_id", "work_dir", "started_at", "finished_at", "usage", "created_at", "updated_at")
    inlines = (JobStepInline, JobOutputInline)

    @admin.display(description=_("Target languages"))
    def targets(self, obj):
        return ", ".join(obj.target_langs)
