from django.db import models


class ParkingSlot(models.Model):
    """One of the 40 slots. `occupied` is written by the simulation
    (or by a manual sensor override)."""
    slot_id = models.CharField(max_length=5, primary_key=True)  # e.g. "B-05"
    lane = models.CharField(max_length=1)
    row = models.PositiveSmallIntegerField()
    occupied = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["lane", "row"]

    def __str__(self):
        return f"{self.slot_id} ({'occupied' if self.occupied else 'free'})"


class LotState(models.Model):
    """Singleton (pk=1): simulated clock and seed of the lot."""
    sim_minute = models.PositiveSmallIntegerField(default=7 * 60 + 30)  # minute of day
    seed = models.IntegerField(default=42)
    updated_at = models.DateTimeField(auto_now=True)

    @classmethod
    def get(cls):
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj

    def __str__(self):
        h, m = divmod(self.sim_minute, 60)
        return f"Lot at {h:02d}:{m:02d} (seed {self.seed})"


class TrainedModel(models.Model):
    """Weights produced by one GA training run. One row is active.

    Fitness = share of search distance saved versus no app (see engine/ga.py).
    """
    w_drive = models.FloatField()
    w_walk = models.FloatField()
    w_clearance = models.FloatField()
    w_obvious = models.FloatField()
    train_fitness = models.FloatField()
    test_fitness = models.FloatField()
    test_acceptance = models.FloatField()
    test_app_m = models.FloatField()       # mean metres driven per car with the app
    test_no_app_m = models.FloatField()    # mean metres driven per car without it
    samples = models.PositiveIntegerField()
    config = models.JSONField(default=dict)
    history_best = models.JSONField(default=list)
    history_mean = models.JSONField(default=list)
    baselines = models.JSONField(default=dict)
    sweep = models.JSONField(default=list)  # app vs no app at fill 0..100%
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    @property
    def weights(self):
        return (self.w_drive, self.w_walk, self.w_clearance, self.w_obvious)

    def __str__(self):
        return f"GA model #{self.pk} saves {self.test_fitness:.0%} search distance"


class ChoiceLog(models.Model):
    """A slot a real user started navigating to. Shows how often real users
    take the suggestion (real acceptance rate)."""
    created_at = models.DateTimeField(auto_now_add=True)
    occupied = models.JSONField(default=list)   # slot ids occupied at that moment
    chosen_slot = models.CharField(max_length=5)
    recommended_slot = models.CharField(max_length=5, blank=True)
    weights_used = models.JSONField(default=dict)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.created_at:%Y-%m-%d %H:%M} -> {self.chosen_slot}"


class PreferenceRequest(models.Model):
    """Audit trail of what the user typed and what the AI did with it."""
    created_at = models.DateTimeField(auto_now_add=True)
    text = models.TextField()
    source = models.CharField(max_length=60)          # "gemini:<model>" or "fallback"
    multipliers = models.JSONField(default=dict)
    base_weights = models.JSONField(default=dict)
    final_weights = models.JSONField(default=dict)
    reason = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.created_at:%Y-%m-%d %H:%M} [{self.source}] {self.text[:40]}"
