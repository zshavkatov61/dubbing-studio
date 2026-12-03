from django.apps import AppConfig
from django.utils.translation import gettext_lazy as _


class DubbingConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "dubbing"
    verbose_name = _("Dubbing")

    def ready(self):
        # Registers the Celery worker_ready handler that marks jobs interrupted by a GPU worker restart.
        from . import signals  # noqa: F401
