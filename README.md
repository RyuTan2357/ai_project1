# ai_project1 — BINUS Maya Smart Parking

Smart Parking optimisation: a Genetic Algorithm **trains** the slot-scoring weights from driver
choices, and Gemini AI translates a driver's free-text need into per-request weight adjustments.

## Run

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/ (app) and http://127.0.0.1:8000/admin/ (data; run
`python manage.py createsuperuser` first). Tests: `python manage.py test ai_app1`.

## Goal

When a driver asks, suggest the free slot they would take immediately ("this is it!") in any
setup from an empty to a full lot, so nobody cruises around looking. Less cruising means less
time and less CO2. For a given set of weights, the suggestion is exact: every free slot is
scored and the best one returned. The GA learns which weights make that suggestion
the one drivers accept.

## How it works

```
 Simulation (seeded, stated assumptions)      GA training                        Per request
 ───────────────────────────────────────      ───────────                        ───────────
 lot filled 0-100% by simulated drivers ─┐    for each (lot, driver):            default weights (GA)
 driver = taste + tolerance + aspiration ─┴─► app: route + cruise if rejected    × Gemini multipliers
 no app: cruise lanes B,C,D,A until happy     no app: cruise                     (exceptions only)
                                              fitness = 1 - app m / no-app m     ─► best free slot ─► route
```

| Part | File | Notes |
|---|---|---|
| Lot geometry + features | `ai_app1/engine/lot.py` | 40 slots, same coordinates as the SVG map. Features 0..1: `drive`, `walk`, `clearance`, `obvious` (gate's lane / end of row). Map scale, lot speed and CO2 factor live here. |
| Simulation + driver model | `ai_app1/engine/simulation.py` | Occupancy by hour or exact fill. Drivers accept a suggestion if it is within their tolerance of the best free slot for them; otherwise they cruise from there. Without the app they cruise until a slot meets their (decaying) aspiration. |
| Genetic Algorithm | `ai_app1/engine/ga.py` | 4 real-valued genes, tournament selection, BLX-α crossover, Gaussian mutation, elitism. Fitness = share of search distance saved vs no app. Baselines and the 0-100% sweep are here too. |
| Gemini | `ai_app1/engine/gemini.py` | Exceptions only (late, luggage, first visit, big car). Returns multipliers 0.25-3.0 per factor via a JSON response schema. Keyword fallback (EN/ID) without a key. |
| Persistence + glue | `ai_app1/models.py`, `ai_app1/services.py` | `ParkingSlot`, `LotState`, `TrainedModel` (weights, metrics, baselines, sweep), `ChoiceLog` (real acceptance rate), `PreferenceRequest`. |
| Page + API | `ai_app1/views.py`, `ai_app1/urls.py`, `ai_app1/templates/ai_app1/index.html` | |
| Report table | `ai_app1/management/commands/evaluate_sweep.py` | `python manage.py evaluate_sweep --per-level 200 --csv sweep.csv` |

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/lot/` | | slots, free count, sim time, seed |
| POST | `/api/lot/simulate/` | `{fill: 0-100, seed}` or `{hour, minute, seed}` or `{scenario: sparse\|busy\|lunch\|evening\|random}` | lot |
| POST | `/api/lot/step/` | `{minutes}` | lot after departures/arrivals |
| POST | `/api/lot/slot/<id>/toggle/` | | lot (manual sensor override) |
| GET | `/api/model/` | | active GA model, metrics, baselines, sweep, assumptions |
| POST | `/api/model/train/` | `{samples, generations, population, seed}` | new model |
| POST | `/api/interpret/` | `{text}` | multipliers, reason, source, default & final weights |
| POST | `/api/recommend/` | `{weights?: {drive, walk, clearance, obvious}}` | best slot + top 5 with features and trip (m, s, g CO2); `lot_full` when no slot |
| POST | `/api/choices/` | `{slot_id, recommended_slot, weights}` | logs a navigation; returns real acceptance rate |

## Assumptions (state these in the report)

| Assumption | Value | Where |
|---|---|---|
| Map scale | 1 map unit = 0.15 m (slot ≈ 4.8 m deep) | `lot.METRES_PER_UNIT` |
| Speed inside the lot | 10 km/h | `lot.LOT_SPEED_KMH` |
| Tailpipe CO2 | 8,887 g/gallon at 22.2 mpg ≈ 249 g/km (US EPA, EPA-420-F-23-014) | `lot.CO2_G_PER_KM` |
| Driver taste (hidden) | drive 0.20, walk 0.40, clearance 0.25, obvious 0.15, ±35% per driver | `simulation.DRIVER_PROFILE` |
| Acceptance tolerance | 0.03-0.12 below the driver's best free slot | `simulation.TOLERANCE_RANGE` |
| Unguided search | lanes B, C, D, A in order; aspiration 80-95% of ideal, halves every ~135 m | `simulation.cruise` |
| Full lot | app tells the driver not to enter (0 m); without app the driver drives one loop | `simulation.guided` / `cruise` |
| Hourly occupancy | BINUS weekday estimate | `simulation.HOURLY_OCCUPANCY` |

## Results (seed 42, 400 samples, 200 lots per fill level)

- Held-out test: 203.6 m driven per car without the app vs 71.1 m with it (65% saved),
  88% of suggestions accepted at once, ≈33 g CO2 and ≈48 s saved per car.
- The GA beats single-factor rules clearly (nearest to gate 38%, nearest to building 23%) and
  beats equal weights and the drivers' own average taste by about 2 points (63%).
- Savings grow with occupancy: about 50-56% at 10-50% full, 72-78% at 70-90% full.
- **In an empty lot the app is worse than no app (≈ -40%)**: drivers find a good slot near the
  gate by themselves, while the suggested slot is often rejected and followed by cruising.
- Separate weights per occupancy band (0-35%, 35-70%, 70-100%) were tested over three runs:
  +0.5 to +2.3 points overall and no change in the empty lot (-31% to -35%), so one weight
  vector is kept. The empty-lot result comes from the driver model: a suggestion must be within
  the driver's tolerance of their best free slot, while without the app any slot meeting their
  aspiration is taken.
