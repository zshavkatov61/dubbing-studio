from django.urls import path

from .consumers import JobsConsumer

websocket_urlpatterns = [
    path("ws/dubbing/", JobsConsumer.as_asgi()),
]
