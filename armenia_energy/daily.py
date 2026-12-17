"""Meter-backed daily site forecasts and turbine-discharge scenarios."""
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd

from .common import DATA, YEREVAN, atomic_write, http_session, local_today, utc_now, write_table
from .models import evaluate
from .physics import hydro_available_kw

PRIOR_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
PRIOR_MODEL = "gfs_seamless"
PRIOR_FIELDS = {
    "shortwave_radiation": ("solar_mj_m2", "W/m²", 0, 1600),
    "precipitation": ("precip_mm", "mm", 0, 1500),
    "snowfall": ("snow_cm", "cm", 0, 1000),
    "temperature_2m": ("temp_c", "°C", -90, 65),
}
COLUMNS = [values[0] for values in PRIOR_FIELDS.values()]
ARCHIVE_START = pd.Timestamp("2024-01-01")


@dataclass(frozen=True)
class MeterSite:
    name: str
    technology: str
    latitude: float
    longitude: float
    capacity_kw: float

    def __post_init__(self):
        if not self.name.strip() or self.technology not in {"solar", "hydro"}:
            raise ValueError("Provide a site name and technology solar or hydro.")
        if not np.isfinite([self.latitude, self.longitude, self.capacity_kw]).all() or not (
            -90 <= self.latitude <= 90 and -180 <= self.longitude <= 180 and self.capacity_kw > 0
        ):
            raise ValueError("Invalid site coordinates or rated AC capacity in kW.")


def _local_dates(values):
    if not values.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Use YYYY-MM-DD Armenian local dates.")
    return pd.to_datetime(values, format="%Y-%m-%d", errors="raise")


def load_meter(file, site, *, now=None):
    """Read actual local-day AC kWh from a meter, with optional release timestamps."""
    frame = pd.read_csv(file)
    required = {"date", "energy_kwh"}
    if missing := required - set(frame):
        raise ValueError(f"Meter CSV is missing {sorted(missing)}.")
    frame["date"] = _local_dates(frame["date"])
    frame["energy_kwh"] = pd.to_numeric(frame["energy_kwh"], errors="raise")
    cols = ["date", "energy_kwh"] + (["available_at"] if "available_at" in frame else [])
    frame = frame[cols].drop_duplicates()
    if frame.empty or frame["date"].duplicated().any():
        raise ValueError("Provide meter rows with one consistent reading per site and date.")
    if not frame["energy_kwh"].between(0, site.capacity_kw * 24 * 1.01).all():
        raise ValueError("Meter energy must lie between zero and rated daily AC capacity, with 1% tolerance.")
    now = utc_now() if now is None else pd.Timestamp(now)
    now = now.tz_convert(YEREVAN).tz_localize(None)
    earliest = frame["date"] + pd.Timedelta(days=1)
    if "available_at" in frame:
        suffix = frame["available_at"].fillna("").astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$")
        if not suffix.all():
            raise ValueError("Every available_at timestamp must include a timezone offset or Z.")
        available = pd.to_datetime(frame["available_at"], utc=True, format="mixed", errors="raise")
        frame["available"] = available.dt.tz_convert(YEREVAN).dt.tz_localize(None)
    else:
        frame["available"] = earliest
    if not frame["available"].between(earliest, now).all():
        raise ValueError("Meter readings must have been available after the local day ended and by collection time.")
    return frame.assign(actual=frame["energy_kwh"] / 1000).set_index("date")[["actual", "available"]].sort_index()


def _daily_weather(payload, lead_days, start, end):
    if payload.get("timezone") != "Asia/Yerevan":
        raise ValueError("Previous Runs returned an unexpected time zone.")
    keys = {}
    for source, (target, units, lower, upper) in PRIOR_FIELDS.items():
        key = f"{source}_previous_day{lead_days + 1}"
        if payload["hourly_units"].get(key) != units:
            raise ValueError(f"Previous Runs returned unexpected units for {source}.")
        keys[key] = target
    frame = pd.DataFrame(payload["hourly"]).rename(columns={"time": "interval_end", **keys})
    frame["interval_end"] = pd.to_datetime(frame["interval_end"], errors="raise")
    if frame["interval_end"].duplicated().any() or frame["interval_end"].dt.tz is not None:
        raise ValueError("Forecast hours must be unique local timestamps.")
    for _, (target, _, lower, upper) in PRIOR_FIELDS.items():
        bad = frame[target].notna() & ~frame[target].between(lower, upper)
        if bad.any():
            raise ValueError(f"Previous Runs has invalid values for {target}.")
    frame = frame.dropna(subset=COLUMNS)
    frame = frame.loc[frame["interval_end"].eq(frame["interval_end"].dt.floor("h"))].copy()
    frame["date"] = (frame["interval_end"] - pd.Timedelta(hours=1)).dt.normalize()
    frame["solar_mj_m2"] *= 0.0036  # W/m² averaged over an hour, converted to MJ/m².
    grouped = frame.groupby("date")
    daily = grouped.agg(solar_mj_m2=("solar_mj_m2", "sum"), precip_mm=("precip_mm", "sum"),
                        snow_cm=("snow_cm", "sum"), temp_c=("temp_c", "mean"))
    return daily.loc[grouped.size().eq(24) & daily.index.to_series().between(start, end)]


def site_forecast_weather(site, start, end, *, lead_days=1, data_dir=DATA, online=True):
    """Cache date-keyed GFS weather fields with a fixed 48–96 hour lead."""
    if lead_days not in {1, 2, 3}:
        raise ValueError("Choose a 1–3 day lead.")
    start, end = max(pd.Timestamp(start), ARCHIVE_START), pd.Timestamp(end)
    data_dir = Path(data_dir)
    tag = f"{site.latitude:.5f}_{site.longitude:.5f}_lead{lead_days}"
    path = data_dir / "site_weather" / f"{tag}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock"), timeout=120):
        prior = pd.read_csv(path, parse_dates=["date"], index_col="date") if path.exists() else pd.DataFrame(columns=COLUMNS)
        missing = pd.date_range(start, end).difference(prior.index)
        if len(missing) and online:
            batches = []
            with http_session() as session:
                # Request bounded windows and the following midnight for the last hour.
                for start_batch in pd.date_range(missing.min(), missing.max(), freq="120D"):
                    end_batch = min(start_batch + pd.Timedelta(days=119), end)
                    if not missing.to_series().between(start_batch, end_batch).any():
                        continue
                    response = session.get(PRIOR_RUNS, params={
                        "latitude": site.latitude, "longitude": site.longitude,
                        "start_date": start_batch.date().isoformat(),
                        "end_date": (end_batch + pd.Timedelta(days=1)).date().isoformat(),
                        "hourly": ",".join(f"{key}_previous_day{lead_days + 1}" for key in PRIOR_FIELDS),
                        "timezone": "Asia/Yerevan", "models": PRIOR_MODEL,
                    }, timeout=(10, 45))
                    response.raise_for_status()
                    batches.append(_daily_weather(response.json(), lead_days, start_batch, end_batch))
                    stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
                    atomic_write(data_dir / "raw" / "site_weather" / f"{tag}-{stamp}.json", response.content)
            prior = pd.concat([prior, *batches]) if not prior.empty else pd.concat(batches)
            prior = prior.loc[~prior.index.duplicated(keep="last")].sort_index()
            prior.index.name = "date"
            write_table(path, prior.reset_index())
    return prior


def forecast_site(site, meter, *, lead_days=1, target=None, data_dir=DATA, online=True, now=None):
    """Train and validate one site's forecast against its own daily meter readings."""
    if lead_days not in {1, 2, 3}:
        raise ValueError("Choose a 1–3 day lead.")
    now = utc_now() if now is None else pd.Timestamp(now)
    local = now.tz_convert(YEREVAN).tz_localize(None)
    target = local.normalize() + pd.Timedelta(days=lead_days) if target is None else pd.Timestamp(target)
    issue = target - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=18)
    if target.tz is not None or target != target.normalize() or local < issue:
        raise ValueError("The fixed schedule issues forecasts at 18:00 Yerevan time. Choose an issued target day.")
    target = target.normalize()
    if not pd.api.types.is_datetime64_any_dtype(meter.index) or meter.empty:
        raise ValueError("Load meter readings with load_meter before forecasting.")
    weather = site_forecast_weather(site, meter.index.min(), target, lead_days=lead_days, data_dir=data_dir, online=online)
    if target not in weather.index:
        raise ValueError("No complete archived forecast is available for the requested target and lead.")
    # Start only when archived forecasts are complete, so the models use the same
    # weather representation for training, evaluation and operations.
    dates = pd.date_range(weather.index.min(), target, freq="D")
    frame = meter.reindex(dates).join(weather.reindex(dates))
    issue_dates = dates - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=18)
    frame["issue"] = issue_dates
    frame["seasonal"] = frame["actual"].shift(7).where(frame["available"].shift(7).le(frame["issue"]))
    angle = 2 * np.pi * (dates.dayofyear - 1) / 365.2425
    frame["season_sin"], frame["season_cos"] = np.sin(angle), np.cos(angle)
    lag = lead_days + 1
    frame["recent_mwh"] = frame["actual"].shift(lag).where(frame["available"].shift(lag).le(frame["issue"]))
    for column in ("precip_mm", "snow_cm", "temp_c"):
        frame[f"{column}_previous_week"] = frame[column].shift(1).rolling(7, min_periods=5).mean()
    complete = frame[COLUMNS].notna().all(axis=1)
    # Remove weather days with missing inputs without compressing the lag index.
    frame = frame.loc[complete].copy()
    features = list(frame.columns.difference(["actual", "available", "issue"], sort=False))
    result = evaluate(frame, features, target, train_min=60, val_size=30, test_size=20, capacity_mwh=site.capacity_kw * 24 / 1000)
    if not np.isfinite(result.forecast[result.selected]):
        raise ValueError("No released site readings precede this forecast.")
    return result


def hydro_scenario(flow, *, capacity_kw, head_m, efficiency=0.85):
    """Compute power from supplied turbine flow and net head, then sum energy by date."""
    columns = ["date", "turbine_flow_m3_s", "operating_hours"]
    frame = flow[columns].copy()
    frame["date"] = _local_dates(frame["date"])
    frame[columns[1:]] = frame[columns[1:]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite([capacity_kw, head_m, efficiency]).all() or not (
        capacity_kw > 0 and head_m > 0 and 0 < efficiency <= 1
    ):
        raise ValueError("Capacity and head must be positive, and efficiency must lie in (0, 1].")
    if (
        not np.isfinite(frame["turbine_flow_m3_s"]).all() or (frame["turbine_flow_m3_s"] < 0).any()
        or not frame["operating_hours"].between(0, 24).all()
        or frame.groupby("date")["operating_hours"].sum().gt(24).any()
    ):
        raise ValueError("Use valid turbine flow and at most 24 operating hours per date.")
    frame["average_operating_kw"] = hydro_available_kw(frame["turbine_flow_m3_s"], head_m, efficiency).clip(upper=capacity_kw)
    frame["estimated_kwh"] = frame["average_operating_kw"] * frame["operating_hours"]
    return frame.groupby("date", as_index=False).agg(
        estimated_kwh=("estimated_kwh", "sum"),
        operating_hours=("operating_hours", "sum"),
        peak_period_kw=("average_operating_kw", "max"),
    )
