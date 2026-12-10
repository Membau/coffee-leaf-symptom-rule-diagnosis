from django.urls import path

from assistant import views

urlpatterns = [
    path("", views.chat_home_view, name="chat_home"),
    path("c/<str:session_id>/", views.chat_home_view, name="chat_session"),
    path("api/send/", views.chat_send_api, name="chat_send_api"),
    path("api/rate/", views.chat_rate_api, name="chat_rate_api"),
    path("api/referral/", views.referral_api, name="referral_api"),
    path("api/delete/<str:session_id>/", views.chat_delete_api, name="chat_delete_api"),
    path("media/<str:filename>", views.serve_uploaded_image, name="serve_media"),
    path("logo.png", views.serve_logo, name="site_logo"),
    path("favicon.ico", views.serve_logo, name="site_favicon"),
]
