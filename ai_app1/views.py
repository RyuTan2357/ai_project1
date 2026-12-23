"""Page view + JSON API for the Smart Parking front end."""
import json
from functools import wraps

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from . import services
from .engine import lot


@ensure_csrf_cookie
def index(request):
    return render(request, "ai_app1/index.html")


def _body(request):
    if not request.body:
        return {}
    try:
        data = json.loads(request.body)
    except json.JSONDecodeError as exc:
        raise ValueError("Body must be JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("Body must be a JSON object")
    return data


def _int(data, key, default, lo, hi):
    try:
        v = int(data.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{key}' must be an integer") from exc
    if not lo <= v <= hi:
        raise ValueError(f"'{key}' must be between {lo} and {hi}")
    return v


def api(view):
    """Turn ValueError into a 400 JSON error instead of a 500 page."""
    @wraps(view)
    def wrapper(request, *args, **kwargs):
        try:
            return JsonResponse(view(request, *args, **kwargs))
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)
    return wrapper


@require_GET
@api
def lot_state(request):
    return services.lot_snapshot()


@require_POST
@api
def lot_simulate(request):
    d = _body(request)
    scenario = d.get("scenario")
    minute = None
    if "hour" in d:
        minute = _int(d, "hour", 9, 0, 23) * 60 + _int(d, "minute", 0, 0, 59)
    fill = _int(d, "fill", 50, 0, 100) / 100 if "fill" in d else None
    seed = d.get("seed")
    seed = _int(d, "seed", 0, 0, 10**9) if seed not in (None, "") else None
    return services.simulate(minute=minute, scenario=scenario, seed=seed, fill=fill)


@require_POST
@api
def lot_step(request):
    return services.step(_int(_body(request), "minutes", 15, 1, 240))


@require_POST
@api
def lot_toggle(request, slot_id):
    if slot_id not in lot.SLOT_BY_ID:
        raise ValueError("Unknown slot")
    return services.toggle_slot(slot_id)


@require_GET
@api
def model_state(request):
    return services.model_summary()


@require_POST
@api
def model_train(request):
    d = _body(request)
    seed = d.get("seed")
    return services.train(
        samples=_int(d, "samples", 400, 50, 2000),
        generations=_int(d, "generations", 30, 5, 200),
        population=_int(d, "population", 30, 6, 200),
        seed=_int(d, "seed", 0, 0, 10**9) if seed not in (None, "") else None,
    )


@require_POST
@api
def interpret(request):
    text = str(_body(request).get("text", "")).strip()
    if not text:
        raise ValueError("'text' is required")
    if len(text) > 1000:
        raise ValueError("'text' is limited to 1000 characters")
    return services.interpret(text)


@require_POST
@api
def recommend(request):
    weights = _body(request).get("weights")
    if weights is not None and not isinstance(weights, dict):
        raise ValueError("'weights' must be an object like {drive, walk, clearance, obvious}")
    return services.recommend(weights)


@require_POST
@api
def choices(request):
    d = _body(request)
    weights = d.get("weights")
    if weights is not None and not isinstance(weights, dict):
        raise ValueError("'weights' must be an object like {drive, walk, clearance, obvious}")
    return services.log_choice(str(d.get("slot_id", "")), d.get("recommended_slot"), weights)
