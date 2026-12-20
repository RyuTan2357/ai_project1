"""Seeded parking-lot simulation: occupancy, drivers, and how drivers search.

Everything here is an explicit, documented ASSUMPTION (no real data is used).

Occupancy  : an hourly curve, or any fill level 0-100%. Lots are filled by
             simulated drivers, so popular slots fill first, like a real lot.
Driver     : personal utility weights over the lot features, a tolerance
             (how much worse than the best free slot they will still accept
             without hesitating), and an aspiration level for unguided search.
Search     : without the app a driver cruises the one-way lanes in order
             (B, C, D, A, B, ...) and takes the first free slot that meets
             their aspiration. Patience decays the longer they cruise.
With app   : the driver drives straight to the recommended slot. If it is good
             enough (within tolerance of the best free slot for them) they park
             at once; otherwise they reject it and start cruising from there.
"""
from dataclasses import dataclass
import math
import random

from . import lot

# Hidden population preference (drive, walk, clearance, obvious). ASSUMPTION.
DRIVER_PROFILE = (0.20, 0.40, 0.25, 0.15)
DRIVER_SPREAD = 0.35          # how much individual drivers differ
TOLERANCE_RANGE = (0.03, 0.12)  # accept a suggestion this close to their best
ASPIRATION_RANGE = (0.80, 0.95) # unguided: wanted share of their ideal slot
PATIENCE_UNITS = 900          # aspiration halves after ~this much cruising
GIVE_UP_LOOPS = 3             # after this many loops take anything / leave
CHOICE_TEMPERATURE = 0.04     # noise when simulated drivers fill the lot

HOURLY_OCCUPANCY = {
    0: 0.03, 1: 0.03, 2: 0.03, 3: 0.03, 4: 0.03, 5: 0.05,
    6: 0.15, 7: 0.45, 8: 0.80, 9: 0.90, 10: 0.92, 11: 0.88,
    12: 0.75, 13: 0.82, 14: 0.85, 15: 0.80, 16: 0.65, 17: 0.50,
    18: 0.40, 19: 0.30, 20: 0.18, 21: 0.10, 22: 0.05, 23: 0.03,
}
SCENARIOS = {"sparse": 7, "busy": 10, "lunch": 12, "evening": 18}

# Lane geometry for cruising (map units). Lanes are one-way northbound.
LANE_ORDER = ["B", "C", "D", "A"]          # gate is on Lane B
LANE_TOP_Y = 80
LANE_LEN = lot.BOTTOM_ROAD_Y - LANE_TOP_Y   # bottom road -> top road
RETURN_LEN = LANE_LEN                       # back down via the perimeter road
PARK_IN = lot.SLOT_W / 2 + (lot.LANES[0]["x"] - lot.LANES[0]["drive_x"])  # aisle -> slot


@dataclass(frozen=True)
class Driver:
    weights: tuple
    tolerance: float
    aspiration: float   # 0..1, share of their best possible utility

    def utility(self, slot_id, occupied):
        f = lot.slot_features(slot_id, occupied)
        return sum(a * b for a, b in zip(self.weights, f))


def target_rate(minute_of_day):
    h, m = divmod(int(minute_of_day) % 1440, 60)
    a, b = HOURLY_OCCUPANCY[h], HOURLY_OCCUPANCY[(h + 1) % 24]
    return a + (b - a) * (m / 60)


def sample_driver(rng):
    w = [max(0.01, p * math.exp(rng.gauss(0, DRIVER_SPREAD))) for p in DRIVER_PROFILE]
    return Driver(weights=lot.normalise(w),
                  tolerance=rng.uniform(*TOLERANCE_RANGE),
                  aspiration=rng.uniform(*ASPIRATION_RANGE))


def driver_choice(occupied, weights, rng):
    """Slot a simulated driver picks when filling the lot (softmax)."""
    ranked = lot.score_slots(occupied, weights)
    if not ranked:
        return None
    best = ranked[0][1]
    exps = [math.exp((s - best) / CHOICE_TEMPERATURE) for _, s, _ in ranked]
    r = rng.random() * sum(exps)
    for (sid, _, _), e in zip(ranked, exps):
        r -= e
        if r <= 0:
            return sid
    return ranked[-1][0]


def fill_lot(n_cars, rng):
    n_cars = max(0, min(len(lot.SLOT_IDS), n_cars))
    occupied = set()
    for _ in range(n_cars):
        if rng.random() < 0.25:  # some cars park anywhere (staff, random)
            occupied.add(rng.choice([s for s in lot.SLOT_IDS if s not in occupied]))
        else:
            occupied.add(driver_choice(occupied, sample_driver(rng).weights, rng))
    return occupied


def generate_occupancy(minute_of_day, seed=None):
    rng = random.Random(seed)
    n = round(target_rate(minute_of_day) * len(lot.SLOT_IDS) + rng.gauss(0, 1.5))
    return fill_lot(n, rng)


def generate_fill(rate, seed=None):
    """Lot filled to exactly `rate` (0..1) of capacity."""
    return fill_lot(round(rate * len(lot.SLOT_IDS)), random.Random(seed))


def step(occupied, minute_of_day, minutes, seed=None):
    """Advance the lot by `minutes`: departures, then arrivals toward target."""
    rng = random.Random(seed)
    occupied = set(occupied)
    new_minute = (minute_of_day + minutes) % 1440
    target = round(target_rate(new_minute) * len(lot.SLOT_IDS))
    leave_p = 1 - (1 - 0.01) ** minutes
    for sid in list(occupied):
        if rng.random() < leave_p:
            occupied.discard(sid)
    arrivals = 0
    while len(occupied) < target:
        sid = driver_choice(occupied, sample_driver(rng).weights, rng)
        if sid is None:
            break
        occupied.add(sid)
        arrivals += 1
    while len(occupied) > target + 2:
        occupied.discard(rng.choice(sorted(occupied)))
    return occupied, new_minute, arrivals


# ------------------------------------------------------------------ search
def _lane_slots_bottom_up(lane):
    return [s for s in sorted(lot.SLOTS, key=lambda s: -s.row) if s.lane == lane]


LANE_SLOTS = {l["id"]: _lane_slots_bottom_up(l["id"]) for l in lot.LANES}
LANE_X = {l["id"]: l["drive_x"] for l in lot.LANES}
BEST_POSSIBLE = {}  # cache: driver weights -> best utility in an empty lot


def _best_possible(driver):
    key = driver.weights
    if key not in BEST_POSSIBLE:
        BEST_POSSIBLE[key] = max(driver.utility(s, set()) for s in lot.SLOT_IDS)
    return BEST_POSSIBLE[key]


def cruise(driver, occupied, start_lane="B", start_y=lot.BOTTOM_ROAD_Y,
           start_x=lot.GATE[0], exclude=()):
    """Unguided search. Returns (distance_units, slot_id or None if left).

    The driver enters `start_lane` at height `start_y`, drives north passing
    slots, and parks in the first free slot whose utility meets their
    aspiration. Aspiration decays with distance cruised (patience).
    """
    free = [s for s in lot.SLOT_IDS if s not in occupied and s not in exclude]
    if not free:
        return LANE_LEN + RETURN_LEN, None  # one loop, finds nothing, leaves
    goal = driver.aspiration * _best_possible(driver)
    dist = abs(start_x - LANE_X[start_lane])
    x_lane = start_lane
    order = LANE_ORDER[LANE_ORDER.index(start_lane):] + LANE_ORDER[:LANE_ORDER.index(start_lane)]
    y = start_y
    for loop in range(GIVE_UP_LOOPS + 1):
        for lane in order:
            if lane != x_lane:
                dist += abs(LANE_X[x_lane] - LANE_X[lane])
                x_lane, y = lane, lot.BOTTOM_ROAD_Y
            for s in LANE_SLOTS[lane]:
                if s.center_y > y or s.id not in free:
                    continue
                need = goal * 0.5 ** (dist / PATIENCE_UNITS) if loop < GIVE_UP_LOOPS else -1
                here = dist + (y - s.center_y)
                if driver.utility(s.id, occupied) >= need:
                    return here + PARK_IN, s.id
            dist += (y - LANE_TOP_Y) + RETURN_LEN
            y = lot.BOTTOM_ROAD_Y
        order = LANE_ORDER
    return dist, None


def guided(driver, occupied, slot_id):
    """Drive to the suggested slot; accept or reject; cruise if rejected.

    Returns (distance_units, accepted: bool).
    """
    if slot_id is None:
        return 0.0, True  # app says the lot is full: driver does not enter
    route = lot.ROUTE_UNITS[slot_id]
    best_free = max(driver.utility(s, occupied) for s in lot.SLOT_IDS if s not in occupied)
    if driver.utility(slot_id, occupied) >= best_free - driver.tolerance:
        return route, True
    s = lot.SLOT_BY_ID[slot_id]
    extra, _ = cruise(driver, occupied, start_lane=s.lane, start_y=s.center_y,
                      start_x=s.drive_x, exclude={slot_id})
    return route - PARK_IN + extra, False


def generate_training_set(n_samples, seed=None):
    """[(occupied_set, Driver), ...] across every fill level 0-100%."""
    rng = random.Random(seed)
    return [(generate_fill(rng.random(), seed=rng.random()), sample_driver(rng))
            for _ in range(n_samples)]
