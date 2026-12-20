from django.contrib import admin

from .models import ChoiceLog, LotState, ParkingSlot, PreferenceRequest, TrainedModel


@admin.register(ParkingSlot)
class ParkingSlotAdmin(admin.ModelAdmin):
    list_display = ("slot_id", "lane", "row", "occupied", "updated_at")
    list_filter = ("lane", "occupied")
    list_editable = ("occupied",)


@admin.register(LotState)
class LotStateAdmin(admin.ModelAdmin):
    list_display = ("__str__", "sim_minute", "seed", "updated_at")


@admin.register(TrainedModel)
class TrainedModelAdmin(admin.ModelAdmin):
    list_display = ("id", "created_at", "is_active", "w_drive", "w_walk", "w_clearance",
                    "w_obvious", "test_fitness", "test_acceptance", "test_app_m", "test_no_app_m")
    list_filter = ("is_active",)


@admin.register(ChoiceLog)
class ChoiceLogAdmin(admin.ModelAdmin):
    list_display = ("created_at", "chosen_slot", "recommended_slot")


@admin.register(PreferenceRequest)
class PreferenceRequestAdmin(admin.ModelAdmin):
    list_display = ("created_at", "source", "text", "reason")
    list_filter = ("source",)
