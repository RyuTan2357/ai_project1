"""Glue between the database and the pure-Python engine."""
import random

from django.db import transaction

from .engine import ga, gemini, lot, simulation
from .models import ChoiceLog, LotState, ParkingSlot, PreferenceRequest, TrainedModel

DEFAULT_WEIGHTS = (0.25, 0.25, 0.25, 0.25)  # used until the GA has been trained once


def weights_dict(w):
    return {k: round(float(v), 4) for k, v in zip(lot.FEATURES, w)}


def weights_from_dict(d):
    try:
        return lot.normalise([float(d.get(k, 0)) for k in lot.FEATURES])
    except (TypeError, ValueError) as exc:
        raise ValueError("'weights' values must be numbers") from exc


# ---------------------------------------------------------------- lot state
def ensure_slots():
    if ParkingSlot.objects.count() != len(lot.SLOTS):
        with transaction.atomic():
            ParkingSlot.objects.exclude(slot_id__in=lot.SLOT_IDS).delete()
            for s in lot.SLOTS:
                ParkingSlot.objects.get_or_create(slot_id=s.id, defaults={"lane": s.lane, "row": s.row})
            state = LotState.get()
            _write_occupancy(simulation.generate_occupancy(state.sim_minute, seed=state.seed))


def occupied_set():
    ensure_slots()
    return set(ParkingSlot.objects.filter(occupied=True).values_list("slot_id", flat=True))


def _write_occupancy(occupied):
    ParkingSlot.objects.filter(slot_id__in=occupied).update(occupied=True)
    ParkingSlot.objects.exclude(slot_id__in=occupied).update(occupied=False)


def lot_snapshot():
    occ = occupied_set()
    state = LotState.get()
    h, m = divmod(state.sim_minute, 60)
    return {
        "slots": [{"id": sid, "occupied": sid in occ} for sid in lot.SLOT_IDS],
        "free": len(lot.SLOT_IDS) - len(occ),
        "total": len(lot.SLOT_IDS),
        "sim_minute": state.sim_minute,
        "sim_time": f"{h:02d}:{m:02d}",
        "target_rate": round(simulation.target_rate(state.sim_minute), 3),
        "seed": state.seed,
    }


def simulate(minute=None, scenario=None, seed=None, fill=None):
    """New lot from a time of day, a scenario, or an exact fill level (0..1)."""
    ensure_slots()
    state = LotState.get()
    if scenario == "random":
        minute = random.randrange(6 * 60, 21 * 60)
    elif scenario in simulation.SCENARIOS:
        minute = simulation.SCENARIOS[scenario] * 60
    if minute is not None:
        state.sim_minute = int(minute) % 1440
    state.seed = int(seed) if seed is not None else random.randrange(1_000_000)
    state.save()
    if fill is not None:
        _write_occupancy(simulation.generate_fill(fill, seed=state.seed))
    else:
        _write_occupancy(simulation.generate_occupancy(state.sim_minute, seed=state.seed))
    return lot_snapshot()


def step(minutes):
    state = LotState.get()
    occ, new_minute, _ = simulation.step(occupied_set(), state.sim_minute, minutes,
                                         seed=random.random())
    state.sim_minute = new_minute
    state.save()
    _write_occupancy(occ)
    return lot_snapshot()


def toggle_slot(slot_id):
    ensure_slots()
    slot = ParkingSlot.objects.get(slot_id=slot_id)
    slot.occupied = not slot.occupied
    slot.save(update_fields=["occupied", "updated_at"])
    return lot_snapshot()


# ---------------------------------------------------------------- GA model
def active_model():
    return TrainedModel.objects.filter(is_active=True).first()


def base_weights():
    m = active_model()
    return m.weights if m else DEFAULT_WEIGHTS


def real_acceptance():
    logs = list(ChoiceLog.objects.exclude(recommended_slot="").values_list("chosen_slot", "recommended_slot"))
    if not logs:
        return {"count": 0, "rate": None}
    return {"count": len(logs), "rate": round(sum(c == r for c, r in logs) / len(logs), 4)}


def model_summary(m=None):
    m = m or active_model()
    if not m:
        return {"trained": False, "weights": weights_dict(DEFAULT_WEIGHTS),
                "real_acceptance": real_acceptance()}
    saved = lot.trip_stats((m.test_no_app_m - m.test_app_m) / lot.METRES_PER_UNIT)
    return {
        "trained": True,
        "id": m.pk,
        "created_at": m.created_at.isoformat(),
        "weights": weights_dict(m.weights),
        "train_fitness": round(m.train_fitness, 4),
        "test_fitness": round(m.test_fitness, 4),
        "test_acceptance": round(m.test_acceptance, 4),
        "test_app_m": round(m.test_app_m, 1),
        "test_no_app_m": round(m.test_no_app_m, 1),
        "saved_per_car": saved,
        "samples": m.samples,
        "config": m.config,
        "history_best": m.history_best,
        "history_mean": m.history_mean,
        "baselines": m.baselines,
        "sweep": m.sweep,
        "real_acceptance": real_acceptance(),
        "assumptions": {
            "metres_per_unit": lot.METRES_PER_UNIT,
            "lot_speed_kmh": lot.LOT_SPEED_KMH,
            "co2_g_per_km": round(lot.CO2_G_PER_KM, 1),
            "driver_profile": weights_dict(simulation.DRIVER_PROFILE),
        },
    }


def train(samples=400, generations=30, population=30, seed=None, test_fraction=0.25,
          sweep_per_level=60):
    """Train on simulated (lot, driver) pairs at every fill level 0-100%."""
    rng = random.Random(seed)
    data = simulation.generate_training_set(samples, seed=rng.random())
    n_test = max(1, int(len(data) * test_fraction))
    test, train_set = data[:n_test], data[n_test:]

    cfg = ga.GAConfig(population=population, generations=generations, seed=rng.randrange(10**9))
    result = ga.train(train_set, cfg)
    test_prepared = ga.prepare(test)
    t = ga.evaluate(result.weights, test_prepared)
    sweep = ga.sweep(result.weights, per_level=sweep_per_level, seed=rng.randrange(10**9))

    with transaction.atomic():
        TrainedModel.objects.filter(is_active=True).update(is_active=False)
        m = TrainedModel.objects.create(
            w_drive=result.weights[0], w_walk=result.weights[1],
            w_clearance=result.weights[2], w_obvious=result.weights[3],
            train_fitness=result.fitness, test_fitness=t["fitness"],
            test_acceptance=t["acceptance"],
            test_app_m=lot.units_to_m(t["app_units"]),
            test_no_app_m=lot.units_to_m(t["no_app_units"]),
            samples=len(data),
            config={"population": population, "generations": generations,
                    "mutation_rate": cfg.mutation_rate, "crossover_rate": cfg.crossover_rate,
                    "test_fraction": test_fraction},
            history_best=result.history_best, history_mean=result.history_mean,
            baselines=ga.baselines(test_prepared), sweep=sweep, is_active=True,
        )
    return model_summary(m)


# ---------------------------------------------------------------- AI + recommend
def interpret(text):
    base = base_weights()
    out = gemini.interpret(text)
    final = gemini.apply_multipliers(base, out["multipliers"])
    PreferenceRequest.objects.create(
        text=text, source=out["source"], multipliers=out["multipliers"],
        base_weights=weights_dict(base), final_weights=weights_dict(final), reason=out["reason"],
    )
    return {
        "source": out["source"],
        "reason": out["reason"],
        "error": out.get("error"),
        "multipliers": out["multipliers"],
        "base_weights": weights_dict(base),
        "weights": weights_dict(final),
    }


def recommend(weights=None, top_n=5):
    w = weights_from_dict(weights) if weights else base_weights()
    ranked = lot.score_slots(occupied_set(), w)
    rows = [{
        "id": sid,
        "score": round(score, 4),
        "features": dict(zip(lot.FEATURES, (round(x, 3) for x in f))),
        "trip": lot.trip_stats(lot.ROUTE_UNITS[sid]),
    } for sid, score, f in ranked[:top_n]]
    return {
        "weights": weights_dict(w),
        "best": rows[0] if rows else None,
        "ranked": rows,
        "free": len(ranked),
        "lot_full": not ranked,
        "message": "Lot is full. Do not enter; try another lot." if not ranked else "",
    }


def log_choice(slot_id, recommended=None, weights=None):
    occ = occupied_set()
    if slot_id not in lot.SLOT_BY_ID:
        raise ValueError("Unknown slot")
    if slot_id in occ:
        raise ValueError("Slot is occupied")
    ChoiceLog.objects.create(occupied=sorted(occ), chosen_slot=slot_id,
                             recommended_slot=recommended or "", weights_used=weights or {})
    return {"logged": True, "real_acceptance": real_acceptance()}
