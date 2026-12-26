from django.apps import AppConfig
from django.utils.translation import gettext_lazy as _


class DubbingConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "dubbing"
    verbose_name = _("Dubbing")

    def ready(self):
        # Registers the Celery worker_ready handler that marks jobs interrupted by a GPU worker restart, and the
        # editor's task (dubbing.edit is in editing.py, which Celery's search for tasks.py modules does not see:
        # a worker must know the task before the first request comes, whatever else it happens to import).
        from . import editing, signals  # noqa: F401
