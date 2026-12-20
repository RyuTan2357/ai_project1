"""Genetic Algorithm that TRAINS the scoring weights to cut search driving.

Goal       : the suggested slot should be one the driver takes at once
             ("this is it!"), so nobody cruises around looking. Less cruising
             means less time and less CO2.
Chromosome : real vector (w_drive, w_walk, w_clearance, w_obvious) in [0, 1]
Fitness    : share of search distance saved versus no app, averaged over
             simulated (lot, driver) pairs at every fill level 0-100%:
                 fitness = 1 - mean(distance with app) / mean(distance without app)
             distance with app = route to the suggested slot, plus the cruising
             that follows if the driver rejects it.
Selection  : tournament (k=3)
Crossover  : BLX-alpha blend crossover
Mutation   : Gaussian, clipped to [0, 1]
Elitism    : best `elite` individuals copied unchanged

The suggested slot jumps from one slot to another as the weights change, so
fitness is a step function with no gradient. That is why a GA is used.
"""
from dataclasses import dataclass, field
import random

from . import lot, simulation

N_GENES = len(lot.FEATURES)


@dataclass
class GAConfig:
    population: int = 30
    generations: int = 30
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    mutation_sigma: float = 0.12
    tournament_k: int = 3
    elite: int = 2
    blx_alpha: float = 0.3
    seed: int | None = None


@dataclass
class GAResult:
    weights: tuple
    fitness: float
    acceptance: float
    app_units: float
    no_app_units: float
    history_best: list = field(default_factory=list)
    history_mean: list = field(default_factory=list)


def prepare(dataset):
    """Pre-compute everything that does not depend on the weights.

    For each (lot, driver): the features of every free slot, the distance the
    driver drives if that slot is suggested (route + cruising if rejected),
    whether they accept it, and the no-app cruising distance.
    """
    prepared = []
    for occupied, driver in dataset:
        free = [sid for sid in lot.SLOT_IDS if sid not in occupied]
        no_app, _ = simulation.cruise(driver, occupied)
        if not free:
            prepared.append(([], [], [], no_app))
            continue
        feats, cost, acc = [], [], []
        for sid in free:
            d, ok = simulation.guided(driver, occupied, sid)
            feats.append(lot.slot_features(sid, occupied))
            cost.append(d)
            acc.append(ok)
        prepared.append((feats, cost, acc, no_app))
    return prepared


def evaluate(weights, prepared):
    """Return dict(fitness, acceptance, app_units, no_app_units)."""
    w = lot.normalise(weights)
    app_sum, base_sum, accepted, n_free = 0.0, 0.0, 0, 0
    for feats, cost, acc, no_app in prepared:
        base_sum += no_app
        if not feats:
            continue  # lot full: app says so, 0 distance
        best_i, best_s = 0, -1.0
        for i, f in enumerate(feats):
            sc = w[0] * f[0] + w[1] * f[1] + w[2] * f[2] + w[3] * f[3]
            if sc > best_s + 1e-12:
                best_i, best_s = i, sc
        app_sum += cost[best_i]
        accepted += acc[best_i]
        n_free += 1
    n = len(prepared) or 1
    return {
        "fitness": 1 - app_sum / base_sum if base_sum else 0.0,
        "acceptance": accepted / (n_free or 1),
        "app_units": app_sum / n,
        "no_app_units": base_sum / n,
    }


def _clip(x):
    return min(1.0, max(0.0, x))


def train(dataset, config=None, on_generation=None):
    cfg = config or GAConfig()
    rng = random.Random(cfg.seed)
    data = prepare(dataset)
    if not data:
        raise ValueError("Training set has no usable choices.")

    pop = [[rng.random() for _ in range(N_GENES)] for _ in range(cfg.population)]
    cache = {}

    def fit(ind):
        key = tuple(round(g, 6) for g in lot.normalise(ind))
        if key not in cache:
            cache[key] = evaluate(ind, data)
        return cache[key]["fitness"]

    def tournament(scored):
        picks = rng.sample(scored, cfg.tournament_k)
        return max(picks, key=lambda t: t[1])[0]

    hist_best, hist_mean = [], []
    best_ind, best_fit = None, -1e9

    for gen in range(cfg.generations):
        scored = [(ind, fit(ind)) for ind in pop]
        scored.sort(key=lambda t: t[1], reverse=True)
        if scored[0][1] > best_fit:
            best_ind, best_fit = list(scored[0][0]), scored[0][1]
        hist_best.append(round(scored[0][1], 5))
        hist_mean.append(round(sum(s for _, s in scored) / len(scored), 5))
        if on_generation:
            on_generation(gen, scored[0][1])

        nxt = [list(ind) for ind, _ in scored[:cfg.elite]]
        while len(nxt) < cfg.population:
            p1, p2 = tournament(scored), tournament(scored)
            if rng.random() < cfg.crossover_rate:
                child = []
                for a, b in zip(p1, p2):
                    lo, hi = min(a, b), max(a, b)
                    d = (hi - lo) * cfg.blx_alpha
                    child.append(_clip(rng.uniform(lo - d, hi + d)))
            else:
                child = list(p1)
            for i in range(N_GENES):
                if rng.random() < cfg.mutation_rate:
                    child[i] = _clip(child[i] + rng.gauss(0, cfg.mutation_sigma))
            nxt.append(child)
        pop = nxt

    final = evaluate(best_ind, data)
    return GAResult(
        weights=lot.normalise(best_ind),
        fitness=final["fitness"],
        acceptance=final["acceptance"],
        app_units=final["app_units"],
        no_app_units=final["no_app_units"],
        history_best=hist_best,
        history_mean=hist_mean,
    )


BASELINES = {
    "equal_weights": (1, 1, 1, 1),
    "nearest_to_gate": (1, 0, 0, 0),
    "nearest_to_building": (0, 1, 0, 0),
    "driver_preference": simulation.DRIVER_PROFILE,
}


def baselines(prepared):
    """Reference points for the report: is the GA better than simple rules?"""
    out = {}
    for name, w in BASELINES.items():
        r = evaluate(w, prepared)
        out[name] = {"fitness": round(r["fitness"], 4), "acceptance": round(r["acceptance"], 4),
                     "app_m": round(lot.units_to_m(r["app_units"]), 1)}
    no_app = sum(p[3] for p in prepared) / (len(prepared) or 1)
    out["no_app"] = {"fitness": 0.0, "acceptance": None, "app_m": round(lot.units_to_m(no_app), 1)}
    return out


def sweep(weights, levels=range(0, 101, 10), per_level=60, seed=0):
    """App vs no app at each fill level, for the report and the UI chart."""
    rng = random.Random(seed)
    rows = []
    for pct in levels:
        data = [(simulation.generate_fill(pct / 100, seed=rng.random()), simulation.sample_driver(rng))
                for _ in range(per_level)]
        prepared = prepare(data)
        r = evaluate(weights, prepared)
        saved_units = r["no_app_units"] - r["app_units"]
        # guarantees for the report
        for occ, _ in data:
            ranked = lot.score_slots(occ, weights)
            if ranked:
                assert ranked[0][0] not in occ
            else:
                assert len(occ) == len(lot.SLOT_IDS)
        rows.append({
            "fill_pct": pct,
            "no_app_m": round(lot.units_to_m(r["no_app_units"]), 1),
            "app_m": round(lot.units_to_m(r["app_units"]), 1),
            "saved_pct": round(100 * r["fitness"], 1),
            "acceptance_pct": round(100 * r["acceptance"], 1) if pct < 100 else None,
            "co2_saved_g": lot.trip_stats(saved_units)["co2_g"],
            "time_saved_s": lot.trip_stats(saved_units)["seconds"],
        })
    return rows
