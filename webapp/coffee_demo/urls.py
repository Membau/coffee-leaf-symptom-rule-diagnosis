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
    path("chat/", views.chat_view, name="chat"),
    path("chat/export/", views.chat_export_view, name="chat_export"),
    path("chat/api/send/", views.chat_send_api, name="chat_send_api"),
    path("chat/api/rate/", views.chat_rate_api, name="chat_rate_api"),
    path("chat/api/delete/<str:session_id>/", views.chat_delete_api, name="chat_delete_api"),
    path("chat/<str:session_id>/", views.chat_view, name="chat_session"),
    path("media/<path:path>", serve, {"document_root": settings.MEDIA_ROOT}),
    path("outputs/<path:path>", serve, {"document_root": settings.OUTPUTS_ROOT}),
    path("test_img/<path:path>", serve, {"document_root": settings.TEST_IMG_ROOT}),
]
