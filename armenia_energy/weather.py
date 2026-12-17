"""Weather data at Armenian local days and engineering estimates of solar output."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import atomic_write, http_session, local_today, utc_now
from .physics import solar_ac_before_clipping

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY = {
    "shortwave_radiation_sum": ("solar_mj_m2", "MJ/m²"),
    "precipitation_sum": ("precip_mm", "mm"),
    "snowfall_sum": ("snow_cm", "cm"),
    "temperature_2m_mean": ("temp_c", "°C"),
    "daylight_duration": ("daylight_s", "s"),
}
WEATHER_COLUMNS = [name for name, _ in DAILY.values()]
POINTS = {
    "yerevan": (40.1792, 44.4991),
    "sevan": (40.56, 44.99),
    "vorotan": (39.53, 46.03),
    "gyumri": (40.789, 43.848),
    "masrik": (40.184, 45.773),
}


def archive_params(coordinates, start, end):
    return {
        "latitude": coordinates[0], "longitude": coordinates[1],
        "start_date": pd.Timestamp(start).date().isoformat(), "end_date": pd.Timestamp(end).date().isoformat(),
        "daily": ",".join(DAILY), "timezone": "Asia/Yerevan", "models": "era5",
    }


def clean_archive(payload, point):
    daily = payload["daily"]
    units = payload["daily_units"]
    for field, (_, unit) in DAILY.items():
        if units.get(field) != unit:
            raise ValueError(f"Unexpected unit for {field}: {units.get(field)}")
    if payload.get("timezone") != "Asia/Yerevan":
        raise ValueError("Unexpected archive time zone.")
    frame = pd.DataFrame(daily).rename(columns={"time": "date", **{k: v[0] for k, v in DAILY.items()}})
    frame = frame[["date", *WEATHER_COLUMNS]].copy()
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if frame["date"].duplicated().any():
        raise ValueError(f"Duplicate weather date for {point}.")
    frame[WEATHER_COLUMNS] = frame[WEATHER_COLUMNS].apply(pd.to_numeric, errors="raise")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        raise ValueError(f"No complete weather days for {point}.")
    invalid = (
        ~frame["solar_mj_m2"].between(0, 50) | ~frame["precip_mm"].between(0, 1500)
        | ~frame["snow_cm"].between(0, 1000) | ~frame["temp_c"].between(-90, 65)
        | ~frame["daylight_s"].between(0, 86_400)
    )
    if invalid.any():
        raise ValueError(f"Implausible archive weather values for {point}.")
    return frame.assign(point=point, model="era5")


def update_archive(point, coordinates, start, end, session, data_dir):
    response = session.get(ARCHIVE, params=archive_params(coordinates, start, end), timeout=(10, 60))
    response.raise_for_status()
    frame = clean_archive(response.json(), point)
    if not frame["date"].between(pd.Timestamp(start), pd.Timestamp(end)).all():
        raise ValueError(f"Archive returned dates outside the request for {point}.")
    stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
    atomic_write(Path(data_dir) / "raw" / "weather" / f"{point}-{stamp}.json", response.content)
    return frame


@dataclass(frozen=True)
class SolarSite:
    latitude: float = 40.1792
    longitude: float = 44.4991
    dc_kwp: float = 5.0
    inverter_kw: float = 5.0
    tilt_deg: float = 30.0
    compass_deg: float = 180.0
    losses: float = 0.14
    noct_c: float = 45.0
    temperature_coefficient: float = -0.004

    def __post_init__(self):
        limits = {
            "latitude": (-90, 90), "longitude": (-180, 180),
            "dc_kwp": (1e-6, np.inf), "inverter_kw": (1e-6, np.inf),
            "tilt_deg": (0, 90), "compass_deg": (0, 360), "losses": (0, 0.99),
            "noct_c": (20, 90), "temperature_coefficient": (-0.02, 0),
        }
        for name, (lower, upper) in limits.items():
            value = getattr(self, name)
            if not np.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name} must be finite and within [{lower}, {upper}].")


def solar_forecast(site=SolarSite(), *, start=None, days=3, raw_dir=None, payload=None):
    """Estimate AC power and energy from hourly irradiance on the panel plane."""
    start = local_today() + pd.Timedelta(days=1) if start is None else pd.Timestamp(start)
    if start != start.normalize() or start.tz is not None or not isinstance(days, int) or not 1 <= days <= 10:
        raise ValueError("Choose an Armenian local date and between 1 and 10 days.")
    end = start + pd.Timedelta(days=days)
    fields = {
        "global_tilted_irradiance": ("plane_irradiance_w_m2", "W/m²"),
        "temperature_2m": ("air_temp_c", "°C"),
        "relative_humidity_2m": ("humidity_pct", "%"),
        "cloud_cover": ("cloud_pct", "%"),
        "visibility": ("visibility_m", "m"),
    }
    if payload is None:
        with http_session() as session:
            response = session.get(FORECAST, params={
                "latitude": site.latitude, "longitude": site.longitude,
                "hourly": ",".join(fields), "daily": "daylight_duration",
                "tilt": site.tilt_deg, "azimuth": site.compass_deg - 180,
                "timezone": "Asia/Yerevan", "start_date": start.date().isoformat(),
                "end_date": end.date().isoformat(),
            }, timeout=(10, 35))
            response.raise_for_status()
            payload = response.json()
            if raw_dir is not None:
                stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
                packet = {"weather": payload, "query_url": response.url, "captured_at": stamp}
                atomic_write(Path(raw_dir) / f"solar-{stamp}.json", json.dumps(packet).encode())
    if payload["timezone"] != "Asia/Yerevan":
        raise ValueError("Unexpected solar forecast time zone.")
    for field, (_, unit) in fields.items():
        if payload["hourly_units"].get(field) != unit:
            raise ValueError(f"Unexpected forecast unit for {field}.")
    frame = pd.DataFrame(payload["hourly"]).rename(columns={"time": "interval_end", **{k: v[0] for k, v in fields.items()}})
    frame["interval_end"] = pd.to_datetime(frame["interval_end"])
    frame = frame.loc[frame["interval_end"].gt(start) & frame["interval_end"].le(end)].copy()
    expected = pd.date_range(start + pd.Timedelta(hours=1), end, freq="h")
    if not pd.DatetimeIndex(frame["interval_end"]).equals(expected):
        raise ValueError("Forecast is missing or duplicates hours of the requested period.")
    for key, low, high in (("plane_irradiance_w_m2", 0, 1600), ("air_temp_c", -90, 65)):
        if not frame[key].between(low, high).all():
            raise ValueError(f"Incomplete or implausible solar forecast field {key}.")
    frame["interval_start"] = frame["interval_end"] - pd.Timedelta(hours=1)
    frame["date"] = frame["interval_start"].dt.normalize()
    irradiance = frame["plane_irradiance_w_m2"]
    ac_kw = solar_ac_before_clipping(
        irradiance, frame["air_temp_c"], site.dc_kwp, site.losses, site.noct_c, site.temperature_coefficient,
    )
    frame["average_ac_kw"] = ac_kw.clip(0, site.inverter_kw)
    frame["energy_kwh"] = frame["average_ac_kw"]  # Each row integrates one hour.
    daily = frame.groupby("date").agg(energy_kwh=("energy_kwh", "sum"), peak_hourly_kw=("average_ac_kw", "max"))
    daylight = pd.DataFrame(payload["daily"])
    if payload["daily_units"].get("daylight_duration") != "s":
        raise ValueError("Unexpected daylight duration unit.")
    daylight.index = pd.to_datetime(daylight["time"])
    if not daylight.index.is_unique:
        raise ValueError("Daily forecast includes duplicate dates.")
    duration = daylight["daylight_duration"].reindex(daily.index)
    if not duration.between(0, 86_400).all():
        raise ValueError("Daily forecast is missing a valid daylight duration.")
    daily["daylight_hours"] = duration / 3600
    daily["mean_humidity_pct"] = frame.groupby("date")["humidity_pct"].mean()
    daily["median_visibility_km"] = frame.groupby("date")["visibility_m"].median() / 1000
    return frame.reset_index(drop=True), daily.reset_index()
