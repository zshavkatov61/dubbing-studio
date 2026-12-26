from django.urls import path

from rest_framework.routers import DefaultRouter

from . import views

app_name = "dubbing"

router = DefaultRouter()
router.register("jobs", views.JobViewSet, basename="job")

api_urlpatterns = [
    path("uploads/", views.UploadView.as_view(), name="upload"),
    path("host/", views.HostView.as_view(), name="host"),
    *router.urls,
]

page_urlpatterns = [
    path("studio/", views.studio, name="studio"),
    path("studio/usage/", views.usage_report, name="usage"),
    path("studio/<uuid:uid>/editor/<str:lang>/", views.editor_page, name="editor"),
]
