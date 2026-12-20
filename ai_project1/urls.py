"""URL configuration for ai_project1."""
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("ai_app1.urls")),
]
