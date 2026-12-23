"""Translate a driver's free-text need into weight adjustments.

The GA-trained weights are the DEFAULT for everyone: the slot most drivers
accept at once, so nobody cruises. Gemini only handles EXCEPTIONS (in a hurry,
carrying luggage, first visit, big car...). It returns MULTIPLIERS (0.25-3.0)
per factor, applied on top of the default.

No API key? `interpret()` falls back to a keyword rule set (English +
Bahasa Indonesia) so the app still works offline and in tests.
"""
import http.client
import json
import os
import re
import urllib.request

from . import lot

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-3.8-flash"
MULT_MIN, MULT_MAX = 0.25, 3.0

SYSTEM_PROMPT = """You adjust a smart-parking recommender for a university car park.
Its default weights were trained to suggest the slot most drivers accept at
once, which cuts time and CO2 spent cruising for a spot. Each free slot is
scored with four factors:
- drive: short driving route from the gate to the slot
- walk: short walk from the slot to the campus building (North Lobby)
- clearance: free neighbouring slots, so parking is easy and doors open wide
- obvious: easy to find without searching (on the gate's lane, end of a row)
Read the driver's message (English or Bahasa Indonesia). Return one multiplier
per factor between 0.25 and 3.0: 1.0 keeps the default, above 1 means the
factor matters more for this driver, below 1 less. Change only factors the
message gives a reason for; keep the default when there is no exception.
Give a one-sentence reason in the driver's language. If the message is not
about parking, return 1.0 for all."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "drive": {"type": "NUMBER"},
        "walk": {"type": "NUMBER"},
        "clearance": {"type": "NUMBER"},
        "obvious": {"type": "NUMBER"},
        "reason": {"type": "STRING"},
    },
    "required": ["drive", "walk", "clearance", "obvious", "reason"],
}

# keyword -> multipliers (drive, walk, clearance, obvious)
FALLBACK_RULES = [
    (r"\b(late|hurry|rush|quick|fast|telat|terlambat|buru|cepat|ngebut)\b", (1.8, 1.6, 0.8, 1.5),
     "In a hurry: shorter drive and walk."),
    (r"\b(heavy|laptop|bags?|carry|rain|raining|hujan|bawaan|barang|berat|payung)\b", (1.0, 2.2, 1.0, 1.0),
     "Carrying things or bad weather: closer to the building."),
    (r"\b(new driver|beginner|nervous|big car|suv|van|wide|pemula|baru bisa|takut|mobil besar|sempit|lebar)\b",
     (1.0, 0.9, 2.5, 1.2), "Wants easy parking: slots with free neighbours."),
    (r"\b(kids?|child|children|stroller|wheelchair|anak|kursi roda|lansia|elderly)\b", (1.0, 1.8, 2.2, 1.0),
     "Needs room to get out and a short walk."),
    (r"\b(leave early|leaving soon|exit|pulang cepat|cuma sebentar|sebentar|quick stop)\b", (2.2, 1.0, 1.0, 1.3),
     "Short stay: close to the gate for a quick exit."),
    (r"\b(exercise|walk is fine|don't mind walking|gak apa jalan|olahraga)\b", (1.0, 0.4, 1.2, 1.0),
     "Doesn't mind walking."),
    (r"\b(first time|new here|visitor|guest|don't know|lost|pertama kali|baru pertama|tamu|bingung|gak tahu|nggak tahu)\b",
     (1.2, 1.0, 1.0, 2.5), "New to the campus: an easy-to-find slot with no lane change."),
]


def _clamp(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 1.0
    return max(MULT_MIN, min(MULT_MAX, x))


def fallback_interpret(text):
    t = text.lower()
    mult = [1.0] * len(lot.FEATURES)
    reasons = []
    for pattern, m, reason in FALLBACK_RULES:
        if re.search(pattern, t):
            mult = [a * b for a, b in zip(mult, m)]
            reasons.append(reason)
    return {
        "multipliers": dict(zip(lot.FEATURES, (round(_clamp(x), 3) for x in mult))),
        "reason": " ".join(reasons) or "No exception detected; using the GA-trained default.",
        "source": "fallback",
    }


def gemini_interpret(text, api_key, model=None, timeout=12):
    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": text[:1000]}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    req = urllib.request.Request(
        API_URL.format(model=model),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.load(resp)
    raw = payload["candidates"][0]["content"]["parts"][0]["text"]
    data = json.loads(raw)
    return {
        "multipliers": {k: round(_clamp(data.get(k)), 3) for k in lot.FEATURES},
        "reason": str(data.get("reason", ""))[:300],
        "source": f"gemini:{model}",
    }


def interpret(text, api_key=None):
    """Gemini if a key is configured and the call works, else keyword rules."""
    text = (text or "").strip()
    if not text:
        out = fallback_interpret("")
        return out
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
    if key:
        try:
            return gemini_interpret(text, key)
        except (OSError, http.client.HTTPException, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            out = fallback_interpret(text)
            out["source"] = "fallback"
            out["error"] = f"Gemini call failed ({type(exc).__name__}); used keyword rules."
            return out
    return fallback_interpret(text)


def apply_multipliers(base_weights, multipliers):
    w = [b * multipliers.get(k, 1.0) for b, k in zip(base_weights, lot.FEATURES)]
    return lot.normalise(w)
