"""Generate planning weather scenarios from a versioned local model artifact."""
from bisect import bisect_right
from datetime import date, timedelta
from functools import lru_cache
from gzip import open as gzip_open
import json
from math import cos, radians
from pathlib import Path
from statistics import mean, median

from .solar_geometry import panel_sun, sun_hours

ARTIFACT = Path(__file__).with_name("sample") / "planning_weather.json.gz"
HORIZONS = ((11, 30), (31, 90), (91, 365), (366, 732))
MODE = "Weather-based planning estimate"
REFERENCE = "Seasonal planning estimate"


def horizon(lead):
    return next((f"{low}–{high}" for low, high in HORIZONS if low <= lead <= high), None)


def seasonal_slot(day):
    # A fixed leap calendar keeps March–December aligned across years.
    return date(2000, day.month, day.day).timetuple().tm_yday


def distance(lat, lon, site):
    return 111 * ((lat-site["lat"])**2 + ((lon-site["lon"])*cos(radians(lat)))**2)**.5


def load_artifact():
    return _load_artifact(date.today())


@lru_cache(maxsize=1)
def _load_artifact(_day):
    try:
        with gzip_open(ARTIFACT, "rt") as stream:
            model = json.load(stream)
        for site in model["sites"]:
            site["ordinals"] = [date.fromisoformat(row[0]).toordinal() for row in site["days"]]
            site["slots"] = [seasonal_slot(date.fromordinal(value)) for value in site["ordinals"]]
        return model
    except (OSError, ValueError, KeyError):
        return None


def neighbors(site, day, cutoff, variant):
    anchor = seasonal_slot(day)
    last = bisect_right(site["ordinals"], cutoff.toordinal())
    if variant == "same_day":
        cases = [row for i, row in enumerate(site["days"][:last])
                 if site["slots"][i] == anchor]
        if not cases and day.month == 2 and day.day == 29:
            return neighbors(site, day.replace(day=28), cutoff, variant)
        return cases
    window = min(24, max(11, (day-cutoff).days // 9))
    recent = variant in {"recent", "recent_smooth"}
    candidates = []
    for index in range(last):
        difference = abs(site["slots"][index] - anchor)
        offset = min(difference, 366 - difference)
        if offset <= window:
            age_penalty = 3.0 * (cutoff.toordinal() - site["ordinals"][index]) / 365 if recent else 0
            candidates.append((offset + age_penalty, site["ordinals"][index], index))
    # Retain whole hourly profiles so dependent weather stays together.
    ranked = sorted(candidates)
    if variant != "year_balanced":
        return [site["days"][index] for _, _, index in ranked[:35]]
    by_year = {}
    for _, _, index in ranked:
        row = site["days"][index]
        by_year.setdefault(row[0][:4], []).append(row)
    # Take one nearby day per year in each pass before repeating a year.
    return [group[position] for position in range(35) for group in by_year.values()
            if position < len(group)][:35]


def _scale(row, coefficients):
    if not coefficients:
        return (1.0, 1.0)
    intercept, weights = coefficients
    response = [max(0.0, min(1.6, base + sum(value*weight for value, weight in zip(row[1], vector, strict=True))))
                for base, vector in zip(intercept, weights, strict=True)]
    # Shrink toward the observed joint weather profile to keep plausible hour-to-hour variability.
    return tuple(min(1.45, max(.55, 1 + .5*(estimate-original) / max(.12, original)))
                 for estimate, original in zip(response, row[2], strict=True))


def horizontal_components(row, sun):
    direct = sum(max(0, up)*dni*ratio for (up, _, _, dni, _), ratio in zip(sun, row[3], strict=True))
    diffuse = sum(ghi*ratio for (_, _, _, _, ghi), ratio in zip(sun, row[4], strict=True))
    return direct/1000, diffuse/1000


def horizontal(row, sun, coefficients=None, *, components=None):
    direct, diffuse = _scale(row, coefficients)
    beam, sky = components if components is not None else horizontal_components(row, sun)
    return beam*direct + sky*diffuse

def condition_summary(ensemble, site, cutoff):
    features = [row[1] for row in ensemble]
    # Regime probabilities refer to any hour of the day except clear, which uses daylight.
    summary = {
        "humidity_pct": round(100*mean(row[1] for row in features), 1),
        "cloud_cover_pct": round(100*mean(row[2] for row in features), 1),
        "fog_favorable_pct": round(100*mean(row[6] > 0 for row in features), 1),
        "rain_chance_pct": round(100*mean(row[4] > 0 for row in features), 1),
        "snow_chance_pct": round(100*mean(row[5] > 0 for row in features), 1),
        "clear_chance_pct": round(100*mean(row[7] for row in features), 1),
        "fog_chance_pct": None,
    }
    # For station-backed fog use observed outcomes in comparable scenarios only.
    observed = [row[6] for row in ensemble if row[6] is not None]
    if site["quality"]["fog_labeled_days"] >= 150 and len(observed) >= 12:
        summary["fog_chance_pct"] = round(100*mean(observed), 1)
    return summary


def forecast_planning(days, today, spec):
    """Return a weather ensemble and diagnostics, or defer to the existing seasonal estimate."""
    model = load_artifact()
    if not model or not days:
        return {}
    cutoff = min(today - timedelta(days=7), date.fromisoformat(model["trained_through"]))
    if today-cutoff > timedelta(days=180):
        return {}
    site = min(model["sites"], key=lambda candidate: distance(spec["latitude"], spec["longitude"], candidate))
    km = distance(spec["latitude"], spec["longitude"], site)
    if km > 65:
        return {}
    output = {}
    for day in days:
        band = horizon((day-today).days)
        method = model["horizons"].get(band, {})
        variant = method.get("validated_variant")
        ensemble = neighbors(site, day, cutoff, variant or "smooth")
        if len(ensemble) < 12:
            continue
        sun = sun_hours(day, round(spec["latitude"], 4), round(spec["longitude"], 4))
        coefficients = model["coefficients"].get("weather" if variant == "recent" else variant)
        summary = condition_summary(ensemble, site, cutoff)
        if km > 18:
            summary["fog_chance_pct"] = None
        weather = {
            **summary, "weather_temp_c": round(mean(mean(row[5]) for row in ensemble), 2),
            "weather_model_version": model["version"], "weather_reference_site": site["name"],
            "weather_reference_km": round(km, 1), "weather_reference_elevation_m": site["elevation"],
            "weather_data_through": cutoff.isoformat(),
            "weather_candidate": variant or "seasonal weather summary",
            "weather_horizon_days": (day-today).days,
            "weather_range_coverage_pct": method.get("coverage_pct"),
            "weather_interval_scale": method.get("interval_scale", 1) if variant else None,
        }
        hourly = []
        if variant:
            for row in ensemble:
                direct_scale, diffuse_scale = _scale(row, coefficients)
                hourly.append([
                    (panel_sun(geometry, r*geometry[3]*direct_scale, d*geometry[4]*diffuse_scale,
                               spec["tilt"], spec["direction"]), temperature)
                    for geometry, r, d, temperature in zip(sun, row[3], row[4], row[5], strict=True)
                ])
            weather["horizontal_sunlight_kwh_m2"] = round(median(horizontal(row, sun, coefficients) for row in ensemble), 3)
        output[day] = (hourly, weather)
    return output
