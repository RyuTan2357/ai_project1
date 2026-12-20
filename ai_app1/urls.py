from django.urls import path

from . import views

app_name = "ai_app1"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/lot/", views.lot_state, name="lot"),
    path("api/lot/simulate/", views.lot_simulate, name="lot-simulate"),
    path("api/lot/step/", views.lot_step, name="lot-step"),
    path("api/lot/slot/<str:slot_id>/toggle/", views.lot_toggle, name="lot-toggle"),
    path("api/model/", views.model_state, name="model"),
    path("api/model/train/", views.model_train, name="model-train"),
    path("api/interpret/", views.interpret, name="interpret"),
    path("api/recommend/", views.recommend, name="recommend"),
    path("api/choices/", views.choices, name="choices"),
]
