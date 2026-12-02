from django.conf import settings
from django.urls import path
from django.views.static import serve

from diagnosis import views

urlpatterns = [
    path("", views.diagnose_view, name="diagnose"),
    path("rules/", views.rules_view, name="rules"),
    path("metrics/", views.metrics_view, name="metrics"),
    path("logs/", views.logs_view, name="logs"),
    path("logs/clear/", views.clear_logs_view, name="clear_logs"),
    path("media/<path:path>", serve, {"document_root": settings.MEDIA_ROOT}),
    path("outputs/<path:path>", serve, {"document_root": settings.OUTPUTS_ROOT}),
    path("test_img/<path:path>", serve, {"document_root": settings.TEST_IMG_ROOT}),
]
