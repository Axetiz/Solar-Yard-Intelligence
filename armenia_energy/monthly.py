"""Monthly PSRC forecasts with conservative release and weather availability."""
import numpy as np
import pandas as pd

from .common import DATA, cached_table, local_today
from .generation import SERIES
from .models import evaluate
from .weather import WEATHER_COLUMNS

WEATHER_POINTS = {
    "sevan_hrazdan": ("sevan",),
    "vorotan": ("vorotan",),
    "small_hydro": ("sevan", "vorotan", "gyumri"),
    "reported_hydro": ("sevan", "vorotan", "gyumri"),
    "solar_fleet": ("yerevan", "gyumri", "masrik"),
    "masrik_1": ("masrik",),
}


def load_monthly(data_dir=DATA):
    generation = cached_table("generation_monthly.csv", data_dir, parse_dates=["month"])
    weather = cached_table("weather_daily.csv", data_dir, parse_dates=["date"])
    if generation.duplicated(["series_id", "month"]).any() or weather.duplicated(["point", "date"]).any():
        raise ValueError("Duplicate dates exist in the generation or weather data.")
    if (
        not generation["series_id"].isin(SERIES).all()
        or not generation["month"].dt.is_month_start.all()
        or not np.isfinite(generation["energy_mwh"]).all()
        or (generation["energy_mwh"] < 0).any()
    ):
        raise ValueError("Generation must contain recognized series and nonnegative MWh by month.")
    return generation, weather


def coverage(generation):
    summary = generation.groupby(["series_id", "name", "scope"]).month.agg(
        first_month="min", last_month="max", reported_months="size",
    ).reset_index()
    starts = summary.first_month.dt.to_period("M").astype("int64")
    ends = summary.last_month.dt.to_period("M").astype("int64")
    return summary.assign(missing_months=ends - starts + 1 - summary.reported_months)


def aggregate_weather(weather, points):
    weather = weather.loc[weather.point.isin(points)].copy()
    weather["month"] = weather["date"].dt.to_period("M").dt.to_timestamp()
    grouped = weather.groupby(["point", "month"])
    # Mean of daily quantities keeps February comparable with longer months.
    monthly = grouped[WEATHER_COLUMNS].mean()
    complete = grouped["date"].nunique().eq(monthly.index.get_level_values("month").days_in_month)
    monthly = monthly.loc[complete]
    per_month = monthly.groupby(level="month")
    # Require the exact regional grid-point set before taking its equal-weight mean.
    return per_month[WEATHER_COLUMNS].mean().loc[per_month.size().eq(len(points))]


def monthly_features(generation, weather, series_id, target, *, release_delay_days=75):
    """Features per target month reflect a forecast issued on the prior month's first day."""
    if series_id not in WEATHER_POINTS or release_delay_days < 0:
        raise ValueError("Unknown monthly series or invalid reporting delay.")
    series = generation.loc[generation.series_id.eq(series_id)].set_index("month")["energy_mwh"].sort_index()
    if series.empty:
        raise ValueError(f"No production records available for {series_id}.")
    dates = pd.date_range(series.index.min(), max(series.index.max(), target), freq="MS")
    frame = pd.DataFrame(index=dates)
    frame.index.name = "month"
    frame["actual"] = series.reindex(dates)
    frame["issue"] = dates - pd.offsets.MonthBegin()
    # Reports are released quarterly. Publication vintages aren't in the historical
    # index, so the simulation delays each entire quarter by the same interval.
    frame["available"] = dates.to_period("Q").end_time.normalize() + pd.Timedelta(days=release_delay_days)
    angle = 2 * np.pi * (dates.month - 1) / 12
    frame["season_sin"] = np.sin(angle)
    frame["season_cos"] = np.cos(angle)
    frame["trend_years"] = (dates.year - 2018) + (dates.month - 1) / 12
    frame["month_days"] = dates.days_in_month
    frame["seasonal"] = frame["actual"].shift(12).where(frame["available"].shift(12).le(frame["issue"]))
    # This lookup ignores intervening observations whose report would be unreleased.
    eligible = frame[["available", "actual"]].dropna().sort_values(["available", "month"])
    issue = frame[["issue"]].reset_index()
    last = pd.merge_asof(issue, eligible.reset_index(), left_on="issue", right_on="available", direction="backward")
    frame["latest_mwh"] = last["actual"].to_numpy()
    frame["months_since_actual"] = (dates.to_period("M").asi8 - last["month_y"].dt.to_period("M").array.asi8).astype(float)
    frame.loc[last["month_y"].isna().to_numpy(), "months_since_actual"] = np.nan

    monthly = aggregate_weather(weather, WEATHER_POINTS[series_id]).reindex(dates)
    for field in WEATHER_COLUMNS:
        frame[f"{field}_3months_ago"] = monthly[field].shift(3)
        frame[f"{field}_prior_season"] = monthly[field].shift(12)
        frame[f"{field}_prior_3month_avg"] = monthly[field].rolling(3).mean().shift(3)
    features = list(frame.columns.difference(["actual", "available", "issue"], sort=False))
    return frame, features


def forecast_monthly(generation, weather, *, target=None, series_ids=None, release_delay_days=75):
    """Return one forecast row for each scope plus the full evaluation objects."""
    target = local_today() + pd.offsets.MonthBegin() if target is None else pd.Timestamp(target)
    if target.tz is not None or target != target.normalize() or not target.is_month_start:
        raise ValueError("Use the first calendar date of the target month.")
    issue = target - pd.offsets.MonthBegin()
    if issue > local_today():
        raise ValueError("The normal forecast issue date has not arrived yet.")
    rows, results = [], {}
    if series_ids is None:
        series_ids = [series_id for series_id in SERIES if series_id in set(generation.series_id)]
    for series_id in series_ids:
        frame, features = monthly_features(generation, weather, series_id, target, release_delay_days=release_delay_days)
        maximum = 55 * 24 * target.days_in_month if series_id == "masrik_1" else None
        evaluation = evaluate(
            frame, features, target, train_min=30, val_size=18, test_size=12, capacity_mwh=maximum,
        )
        name, technology, scope = SERIES[series_id]
        rows.append({
            "target_month": target, "issue_date": issue, "series_id": series_id,
            "name": name, "technology": technology, "scope": scope,
            **{f"{model} MWh": estimate for model, estimate in evaluation.forecast.items()},
            "selected_model": evaluation.selected,
            "selected_mwh": evaluation.forecast[evaluation.selected],
            "lower_error_band_mwh": evaluation.lower, "upper_error_band_mwh": evaluation.upper,
        })
        results[series_id] = evaluation
    return pd.DataFrame(rows), results
