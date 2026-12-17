"""Clean hourly observations and backtest weather models before publishing an artifact."""
import argparse
from collections import defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
from gzip import compress, open as gzip_open
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys
from statistics import mean, median, quantiles
from zoneinfo import ZoneInfo

import numpy as np

from .collect_planning_weather import FIELDS, SITES, payloads, years_before
from .planning_weather import ARTIFACT, HORIZONS, distance, horizontal, horizontal_components, neighbors, seasonal_slot
from .collect_planning_weather import ZONE
from .solar_geometry import sun_hours

DAY = timedelta(days=1)
REGIMES = ("clear", "cloudy", "fog", "daylight_fog", "rain", "snow")
FEATURE_SETS = {
    "cloud": (0, 1, 2, 3, 7, 8),
    "cloud_fog": (0, 1, 2, 3, 6, 7, 8),
    "cloud_precipitation": (0, 1, 2, 3, 4, 5, 7, 8),
    "weather": tuple(range(9)),
}
VARIANTS = ("smooth", "year_balanced", "recent_smooth", *FEATURE_SETS, "weather_weighted", "recent")
ENSEMBLE_VARIANTS = {"year_balanced", "recent_smooth"}


def station_fog(root, station, lat, lon):
    """Return all-day and daylight fog labels where observation coverage supports each label."""
    zone = ZoneInfo(ZONE)
    hours = defaultdict(dict)
    for path in sorted(root.glob(f"noaa-{station}-*.csv.gz")) if station else ():
        with gzip_open(path, "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                raw = row.get("REM") or ""
                if "METAR " not in raw and "SPECI " not in raw:
                    continue
                try:
                    stamp = datetime.fromisoformat(row["DATE"]).replace(tzinfo=timezone.utc).astimezone(zone)
                    visibility, quality, *_ = row["VIS"].split(",")
                except (TypeError, ValueError):
                    continue
                report = re.split(r"\s(?:RMK|BECMG|TEMPO|NOSIG|PROB\d\d)\b", raw, maxsplit=1)[0]
                fog = bool(re.search(r"(?:^|\s)(?:MI|BC|PR|FZ)?FG(?=\s|=|$)", report))
                if fog or quality in {"0", "1", "4", "5"} and visibility != "999999":
                    local = hours[stamp.date()]
                    local[stamp.hour] = fog or local.get(stamp.hour, False)
    for path in sorted(root.glob(f"iem-{station}-*.csv.gz")) if station else ():
        with gzip_open(path, "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    stamp = datetime.fromisoformat(row["valid"]).replace(tzinfo=timezone.utc).astimezone(zone)
                    visibility = float(row["vsby"])
                except (TypeError, ValueError):
                    continue
                if not 0 <= visibility <= 100:
                    continue
                fog = bool(re.search(r"(?:^|\s)(?:MI|BC|PR|FZ)?FG(?=\s|$)", row.get("wxcodes") or ""))
                local = hours[stamp.date()]
                local[stamp.hour] = fog or local.get(stamp.hour, False)
    labels = {}
    for day, observations in hours.items():
        sunlight = sun_hours(day, lat, lon)
        daylight = [hour for hour, geometry in enumerate(sunlight) if geometry[0] > 0]
        reports = [observations[hour] for hour in daylight if hour in observations]
        labels[day] = (
            int(any(observations.values())) if any(observations.values()) or len(observations) >= 18 else None,
            int(any(reports)) if any(reports) or len(reports) >= .75 * len(daylight) else None,
        )
    return labels


def read_hourly(root, index, start, end):
    timestamps = {}
    rejected = set()
    for payload in payloads(root, index, start, end):
        if payload["timezone"] != ZONE or any(payload["hourly_units"].get(name) != bounds[0]
                                              for name, bounds in FIELDS.items()):
            raise ValueError(f"Wrong units or timezone for {SITES[index][0]}")
        data = payload["hourly"]
        for key, *values in zip(data["time"], *(data[name] for name in FIELDS), strict=True):
            try:
                dt = datetime.fromisoformat(key)
            except (TypeError, ValueError):
                continue
            if dt.minute or dt.second or dt.tzinfo or not start <= dt.date() <= end + DAY:
                continue
            parsed = tuple(value if isinstance(value, (float, int)) and isfinite(value) and low <= value <= high else None
                           for value, (_, low, high) in zip(values, FIELDS.values(), strict=True))
            if dt in timestamps and timestamps[dt] != parsed:
                rejected.add(dt)
            timestamps[dt] = parsed
    for key in rejected:
        del timestamps[key]
    return timestamps


def fill_short(values):
    # Only fill bounded gaps of up to two hours with neighbors from the already released archive.
    result = list(values)
    for index, value in enumerate(values):
        if value is not None:
            continue
        before = next((i for i in range(index - 1, max(-1, index - 3), -1) if values[i] is not None), None)
        after = next((i for i in range(index + 1, min(len(values), index + 3)) if values[i] is not None), None)
        if before is not None and after is not None and after - before <= 3:
            result[index] = values[before] + (values[after]-values[before]) * (index-before)/(after-before)
    return result


def clean_site(root, index, start, end):
    name, lat, lon, elevation, station = SITES[index]
    observed_fog = station_fog(root, station, lat, lon)
    hourly = read_hourly(root, index, start, end)
    days, incomplete, filled = [], 0, 0
    for offset in range((end-start).days + 1):
        day = start + offset*DAY
        midnight = datetime.combine(day, datetime.min.time())
        block = [hourly.get(midnight + timedelta(hours=h), (None,)*len(FIELDS)) for h in range(1, 25)]
        columns = list(zip(*block, strict=True))
        for key in (0, 1, 2):
            repaired = fill_short(columns[key])
            filled += sum(a is None and b is not None for a,b in zip(columns[key], repaired, strict=True))
            columns[key] = repaired
        temperature, humidity, dew, cloud, low, wind, rain, snow, dni, dhi, ghi = columns
        sun = sun_hours(day, lat, lon)
        if any(None in values for values in columns[:8]) or any(
            position[0] > 0 and None in values for position, values in zip(sun, zip(dni, dhi, ghi, strict=True), strict=True)
        ):
            incomplete += 1
            continue
        daylight = [index for index, position in enumerate(sun) if position[0] > 0]
        fog_proxy = mean(humidity[i] >= 95 and temperature[i]-dew[i] <= 1.5 and wind[i] < 20 and low[i] >= 35
                         for i in daylight)
        wet = sum(value >= .1 for value in rain)/24
        snowy = sum(value >= .1 for value in snow)/24
        clear = mean(cloud[i] for i in daylight) <= 20 and wet == snowy == 0
        features = [mean(temperature)/30, mean(humidity)/100, mean(cloud)/100, mean(low)/100,
                    wet, snowy, fog_proxy, int(clear), mean(wind)/30]
        direct = [round(min(1.7, value/position[3]), 3) if position[0] > 0 else 0
                  for value, position in zip(dni, sun, strict=True)]
        diffuse = [round(min(1.6, value/max(40, position[4])), 3) if position[0] > 0 else 0
                   for value, position in zip(dhi, sun, strict=True)]
        response = [sum(r*p[i] for r,p in zip(profile,sun,strict=True)) / sum(p[i] for p in sun)
                    for profile,i in ((direct, 3), (diffuse, 4))]
        fog, daylight_fog = observed_fog.get(day, (None, None))
        days.append([day.isoformat(), [round(x, 4) for x in features], response, direct, diffuse,
                     [round(x, 1) for x in temperature], fog,
                     round(sum(value or 0 for value in ghi)/1000, 4), daylight_fog])
    if len(days) < 1400:
        raise ValueError(f"Insufficient complete five-year history: {name} ({len(days)} days)")
    return {
        "name": name, "lat": lat, "lon": lon, "elevation": elevation, "days": days,
        "ordinals": [date.fromisoformat(row[0]).toordinal() for row in days],
        "slots": [seasonal_slot(date.fromisoformat(row[0])) for row in days],
        "quality": {"days": len(days), "days_excluded": incomplete, "filled_values": filled,
                    "fog_labeled_days": sum(row[6] is not None for row in days),
                    "fog_days": sum(row[6] == 1 for row in days),
                    "daylight_fog_labeled_days": sum(row[8] is not None for row in days),
                    "daylight_fog_days": sum(row[8] == 1 for row in days)},
    }


def fit_ridge(sites, cutoff):
    rows = [row for site in sites for row in site["days"] if row[0] <= cutoff]
    x = np.array([row[1] for row in rows])
    y = np.array([row[2] for row in rows])
    coefficients = {}
    uniform = np.ones(len(rows))
    # Use only the training window to estimate rarity and cap the extra weight.
    weights = uniform.copy()
    for index in (5, 6):
        present = x[:, index] > 0
        if present.any():
            boost = min(2.0, max(1.0, .35 / present.mean()))
            weights[present] = np.maximum(weights[present], boost)
    for name, indexes in (*FEATURE_SETS.items(), ("weather_weighted", tuple(range(9)))):
        sample_weights = weights if name == "weather_weighted" else uniform
        center = np.average(x, axis=0, weights=sample_weights)
        target = np.average(y, axis=0, weights=sample_weights)
        subset = (x - center)[:, indexes]
        square_root = np.sqrt(sample_weights)[:, None]
        weighted = subset * square_root
        fit = np.linalg.solve(weighted.T @ weighted + 5*np.eye(len(indexes)),
                              weighted.T @ ((y-target) * square_root))
        padded = np.zeros((x.shape[1], 2))
        padded[list(indexes)] = fit
        coefficients[name] = (target-center @ padded).tolist(), padded.T.tolist()
    return coefficients

def regimes(row):
    _, _, cloud, _, rain, snow, _, clear, _ = row[1]
    return [label for label, present in zip(REGIMES,
            (clear, cloud >= .6, row[6] == 1, row[8] == 1, rain > 0, snow > 0), strict=True) if present]


def predict_cases(sites, end):
    """Daily rolling-origin hindcasts and full-site holdout predictions."""
    cache = {}
    for site in sites:
        others = [other for other in sites if other is not site]
        nearest = min(others, key=lambda other: distance(site["lat"], site["lon"], other))
        for row in site["days"]:
            day = date.fromisoformat(row[0])
            if day < years_before(end, 2):
                continue
            sun = sun_hours(day, site["lat"], site["lon"])
            for low, high in HORIZONS:
                lead = low + (day.toordinal() * 37) % (high-low+1)
                cutoff = day - timedelta(days=lead+7)
                for spatial, resource, training in ((False, site, sites), (True, nearest, others)):
                    ref = neighbors(resource, day, cutoff, "same_day")
                    if len(ref) < 2:
                        continue
                    baseline = median(horizontal(item, sun) for item in ref)
                    # Fit only through the latest completed month at issue time and cache per split.
                    fit_end = (cutoff.replace(day=1)-DAY).isoformat()
                    key = (site["name"] if spatial else None, fit_end)
                    if key not in cache:
                        cache[key] = fit_ridge(training, fit_end)
                    candidates = {}
                    fog_forecasts = {}
                    ensembles = {variant: neighbors(resource, day, cutoff, variant)
                                 for variant in ("smooth", "year_balanced", "recent_smooth")}
                    projected = {}
                    for rows in ensembles.values():
                        for item in rows:
                            if item[0] not in projected:
                                projected[item[0]] = horizontal_components(item, sun)
                    for variant in VARIANTS:
                        key_variant = "recent_smooth" if variant == "recent" else variant
                        ensemble = ensembles[key_variant if key_variant in ENSEMBLE_VARIANTS else "smooth"]
                        if len(ensemble) < 12:
                            break
                        observed = [item[6] for item in ensemble if item[6] is not None]
                        if len(observed) >= 12:
                            fog_forecasts[variant] = mean(observed)
                        weights = cache[key].get("weather" if variant == "recent" else variant)
                        values = [horizontal(item, sun, weights, components=projected[item[0]]) for item in ensemble]
                        bounds = quantiles(values, n=10, method="inclusive")
                        central = median(values)
                        candidates[variant] = (central, bounds[0], bounds[-1])
                    if len(candidates) == len(VARIANTS):
                        yield f"{low}–{high}", {"day": day, "site": site["name"], "spatial": spatial,
                             "actual": row[7], "baseline": baseline, "candidates": candidates, "regimes": regimes(row),
                            "fog_actual": row[6], "fog_forecasts": fog_forecasts}


def mae(cases, variant=None):
    if not cases:
        return None
    return round(mean(abs(item["actual"]-(item["candidates"][variant][0] if variant else item["baseline"]))
                      for item in cases), 4)


def balanced_mae(cases, variant=None):
    """Give each site and season the same influence regardless of available rows."""
    groups = defaultdict(list)
    for case in cases:
        season = (case["day"].month % 12) // 3
        groups[case["site"], season].append(case)
    return round(mean(mae(group, variant) for group in groups.values()), 4) if groups else None


def coverage(cases, variant, scale):
    if not cases:
        return None
    return round(100*mean(center+(lo-center)*scale <= case["actual"] <= center+(hi-center)*scale
                          for case in cases for center,lo,hi in [case["candidates"][variant]]), 1)


def summarized_validation(sites, end):
    grouped = defaultdict(list)
    for band, case in predict_cases(sites, end):
        grouped[band].append(case)
    result = {}
    for low, high in HORIZONS:
        band = f"{low}–{high}"
        cases = grouped[band]
        split = years_before(end, 1)
        val = [item for item in cases if item["day"] <= split and not item["spatial"]]
        test = [item for item in cases if item["day"] > split and not item["spatial"]]
        spatial = [item for item in cases if item["day"] > split and item["spatial"]]
        if min(len(val),len(test),len(spatial)) < 30:
            result[band] = {"validated_variant": None, "validation_cases": len(val), "test_cases": len(test),
                            "site_holdout_cases": len(spatial)}
            continue
        scores = {variant: mae(val, variant) for variant in VARIANTS}
        balanced_scores = {variant: balanced_mae(val, variant) for variant in VARIANTS}
        challenger = min(VARIANTS, key=lambda variant: (balanced_scores[variant], scores[variant]))
        incumbent = "smooth"
        passes = (
            mae(test, challenger) < mae(test, incumbent)
            and balanced_mae(test, challenger) <= balanced_mae(test, incumbent)
            and mae(spatial, challenger) <= 1.02 * mae(spatial, incumbent)
        )
        best = challenger if passes else incumbent
        approved = (scores[best] < mae(val) and mae(test, best) < mae(test)
                    and mae(spatial, best) <= 1.05 * mae(spatial))
        scale = next((factor/20 for factor in range(10,81) if coverage(val,best,factor/20) >= 80), 4)
        fog_errors = [(item["fog_forecasts"][best] - item["fog_actual"])**2 for item in test
                      if item["fog_actual"] is not None and best in item["fog_forecasts"]]
        result[band] = {
            "validated_variant": best if approved else None,
            "tested_variant": best, "validation_challenger": challenger,
            "validation_cases": len(val), "test_cases": len(test), "site_holdout_cases": len(spatial),
            "validation_mae": scores, "site_season_balanced_validation_mae": balanced_scores,
            "validation_baseline_mae": mae(val), "test_mae": mae(test,best), "baseline_mae": mae(test),
            "incumbent_test_mae": mae(test, incumbent), "challenger_test_mae": mae(test, challenger),
            "site_season_balanced_test_mae": balanced_mae(test,best),
            "site_holdout_mae": mae(spatial,best), "site_holdout_baseline_mae": mae(spatial),
            "site_holdout_incumbent_mae": mae(spatial, incumbent),
            "site_holdout_challenger_mae": mae(spatial, challenger),
            "coverage_pct": coverage(test,best,scale) if approved else None, "tested_coverage_pct": coverage(test,best,scale),
            "interval_scale": scale, "fog_cases": len(fog_errors),
            "fog_brier": round(mean(fog_errors), 4) if fog_errors else None,
            "condition_mae": {
                label: {"cases": len(subset), "model_mae": mae(subset,best), "baseline_mae": mae(subset)}
                for label in REGIMES for subset in [[item for item in test if label in item["regimes"]]]
            },
        }
    return result


def build(root, end, path):
    start = years_before(end, 5) + DAY
    sites = [clean_site(root, index, start, end) for index in range(len(SITES))]
    print(f"Cleaned {sum(len(site['days']) for site in sites)} site-days. Running backtests.", file=sys.stderr, flush=True)
    horizons = summarized_validation(sites, end)
    coefficients = fit_ridge(sites, end.isoformat())
    version = sha256(json.dumps([end.isoformat(), horizons, coefficients, sites]).encode()).hexdigest()[:12]
    for site in sites:
        del site["slots"], site["ordinals"]
    model = {"version": f"solar-weather-{version}", "trained_from": start.isoformat(),
             "trained_through": end.isoformat(), "horizons": horizons, "sites": sites, "coefficients": coefficients}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(compress(json.dumps(model, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    tmp.replace(path)
    print(json.dumps({**{k:v for k,v in model.items() if k in {"version","trained_from","trained_through","horizons"}},
                      "sites": {site["name"]: site["quality"] for site in sites}}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("energy_data/weather_planning"))
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    build(args.root, args.end, args.output)


if __name__ == "__main__":
    main()
