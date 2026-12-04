"""
ASGI config: HTTP goes to Django, WebSockets to Channels (the dubbing studio's live job updates, /ws/dubbing/).

Served by gunicorn with uvicorn workers in the containers (backend/scripts/entrypoint.sh) and by Daphne's
runserver in dev. https://channels.readthedocs.io/en/stable/deploying.html
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

# Django must be set up before anything imports models (the consumers do).
django_asgi_app = get_asgi_application()

from channels.auth import AuthMiddlewareStack  # noqa: E402
from channels.routing import ProtocolTypeRouter, URLRouter  # noqa: E402
from channels.security.websocket import AllowedHostsOriginValidator  # noqa: E402

from dubbing.routing import websocket_urlpatterns  # noqa: E402

application = ProtocolTypeRouter(
    {
        "http": django_asgi_app,
        # Session auth (same cookie as the pages) + Origin checked against ALLOWED_HOSTS (no cross-site sockets).
        "websocket": AllowedHostsOriginValidator(AuthMiddlewareStack(URLRouter(websocket_urlpatterns))),
    }
)
