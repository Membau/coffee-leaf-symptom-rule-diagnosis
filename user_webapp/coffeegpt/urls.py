from django.conf import settings
from django.urls import path
from django.views.static import serve

from assistant import views

urlpatterns = [
    path("", views.chat_home_view, name="chat_home"),
    path("c/<str:session_id>/", views.chat_home_view, name="chat_session"),
    path("api/send/", views.chat_send_api, name="chat_send_api"),
    path("api/rate/", views.chat_rate_api, name="chat_rate_api"),
    path("api/delete/<str:session_id>/", views.chat_delete_api, name="chat_delete_api"),
    path("media/<path:path>", serve, {"document_root": settings.MEDIA_ROOT}),
]
