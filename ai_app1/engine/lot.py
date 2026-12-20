"""Parking lot geometry and slot features.

The geometry mirrors the SVG map in the front end (viewBox 400 x 540):
4 lanes (A-D) x 10 rows = 40 slots, gate at the bottom of Lane B,
campus building / North Lobby at the top.

Every feature is normalised to 0..1 where 1 is always "better",
so a slot's score is just a weighted sum.

Features
- drive     : short lane-following route from the gate (less driving, less CO2)
- walk      : short walk from the slot to the North Lobby
- clearance : free neighbours in the same lane (easy to park, doors open wide)
- obvious   : easy to find without searching: on the gate's own lane (no lane
              change) and/or at the end of a row, where it is visible at once
"""
from dataclasses import dataclass
import math

LANES = [
    {"id": "A", "x": 56, "drive_x": 33},
    {"id": "B", "x": 156, "drive_x": 133},
    {"id": "C", "x": 256, "drive_x": 233},
    {"id": "D", "x": 356, "drive_x": 333},
]
ROWS = 10
SLOT_START_Y = 92
SLOT_H = 31
SLOT_GAP = 5
SLOT_W = 32

GATE = (133, 476)          # main gate entry on Lane B (bottom access road)
BOTTOM_ROAD_Y = 476
LOBBY = (200, 40)          # pedestrian exit, North Lobby
GATE_LANE = "B"

FEATURES = ("drive", "walk", "clearance", "obvious")

# ASSUMPTION: map scale. A slot is 32 map units deep, about 4.8 m.
METRES_PER_UNIT = 0.15
# ASSUMPTION: average speed while driving inside the lot.
LOT_SPEED_KMH = 10
# Tailpipe CO2 of an average gasoline car: 8,887 g CO2 per gallon at
# 22.2 mpg (US EPA, EPA-420-F-23-014) = ~400 g/mile = ~249 g/km.
CO2_G_PER_KM = 8887 / 22.2 / 1.609344


@dataclass(frozen=True)
class Slot:
    id: str
    lane: str
    lane_idx: int
    row: int
    center_x: float
    center_y: float
    drive_x: float


def build_slots():
    slots = []
    for lane_idx, lane in enumerate(LANES):
        for r in range(ROWS):
            y = SLOT_START_Y + r * (SLOT_H + SLOT_GAP)
            slots.append(Slot(
                id=f"{lane['id']}-{r + 1:02d}",
                lane=lane["id"],
                lane_idx=lane_idx,
                row=r,
                center_x=lane["x"] + SLOT_W / 2,
                center_y=y + SLOT_H / 2,
                drive_x=lane["drive_x"],
            ))
    return slots


SLOTS = build_slots()
SLOT_BY_ID = {s.id: s for s in SLOTS}
SLOT_IDS = [s.id for s in SLOTS]


def route_points(slot, start=GATE):
    """Same lane-following route the front end draws."""
    pts = [start]
    if abs(start[0] - slot.drive_x) > 10:
        pts.append((start[0], BOTTOM_ROAD_Y))
        pts.append((slot.drive_x, BOTTOM_ROAD_Y))
    pts.append((slot.drive_x, slot.center_y))
    pts.append((slot.center_x, slot.center_y))
    return pts


def route_length(slot, start=GATE):
    pts = route_points(slot, start)
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def walk_length(slot):
    return math.dist((slot.center_x, slot.center_y), LOBBY)


def _minmax_better_low(values):
    lo, hi = min(values.values()), max(values.values())
    span = (hi - lo) or 1.0
    return {k: (hi - v) / span for k, v in values.items()}


def obvious_raw(slot):
    same_lane = 1.0 if slot.lane == GATE_LANE else 0.0
    row_end = 1.0 if slot.row in (0, ROWS - 1) else 0.0
    return 0.7 * same_lane + 0.3 * row_end


# Static features depend only on geometry, so compute them once.
ROUTE_UNITS = {s.id: route_length(s) for s in SLOTS}
DRIVE_SCORE = _minmax_better_low(ROUTE_UNITS)
WALK_SCORE = _minmax_better_low({s.id: walk_length(s) for s in SLOTS})
OBVIOUS_SCORE = {s.id: obvious_raw(s) for s in SLOTS}


def units_to_m(units):
    return units * METRES_PER_UNIT


def trip_stats(distance_units):
    """Metres, seconds and grams of CO2 for a distance driven in the lot."""
    m = units_to_m(distance_units)
    return {
        "metres": round(m, 1),
        "seconds": round(m / (LOT_SPEED_KMH / 3.6), 1),
        "co2_g": round(m / 1000 * CO2_G_PER_KM, 1),
    }


def neighbours(slot):
    out = []
    for dr in (-1, 1):
        r = slot.row + dr
        if 0 <= r < ROWS:
            out.append(f"{slot.lane}-{r + 1:02d}")
    return out


def clearance_score(slot, occupied):
    """1.0 = both neighbours in the lane free (or lot edge), 0 = boxed in."""
    score = 0.0
    for side in (-1, 1):
        r = slot.row + side
        if not (0 <= r < ROWS) or f"{slot.lane}-{r + 1:02d}" not in occupied:
            score += 0.5
    return score


def slot_features(slot_id, occupied):
    s = SLOT_BY_ID[slot_id]
    return (DRIVE_SCORE[slot_id], WALK_SCORE[slot_id], clearance_score(s, occupied),
            OBVIOUS_SCORE[slot_id])


def normalise(weights):
    """Weights -> non-negative, sum to 1 (scores are scale invariant)."""
    w = [max(0.0, float(x)) for x in weights]
    total = sum(w) or 1.0
    return tuple(x / total for x in w)


def score_slots(occupied, weights):
    """Return [(slot_id, score, features), ...] best first."""
    occupied = set(occupied)
    w = normalise(weights)
    ranked = []
    for sid in SLOT_IDS:
        if sid in occupied:
            continue
        f = slot_features(sid, occupied)
        ranked.append((sid, sum(a * b for a, b in zip(w, f)), f))
    ranked.sort(key=lambda t: t[1], reverse=True)
    return ranked
