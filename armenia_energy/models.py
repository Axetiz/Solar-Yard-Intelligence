"""Shared regression and chronological evaluation for monthly and daily forecasts."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINE = "Seasonal baseline"


def regressors():
    """Keep model settings fixed ahead of validation, with modest tree complexity."""
    return {
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"), RandomForestRegressor(
                n_estimators=60, max_depth=5, min_samples_leaf=3, max_features=0.8,
                random_state=42, n_jobs=1,
            ),
        ),
        "Gradient boosting": make_pipeline(
            SimpleImputer(strategy="median"), GradientBoostingRegressor(
                n_estimators=60, max_depth=2, min_samples_leaf=4,
                learning_rate=0.05, loss="huber", random_state=42,
            ),
        ),
        "KNN": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            KNeighborsRegressor(n_neighbors=5, weights="distance", algorithm="kd_tree"),
        ),
    }


@dataclass
class Evaluation:
    forecast: pd.Series
    validation: pd.DataFrame
    test: pd.DataFrame
    predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    selected: str
    lower: float
    upper: float


def _forecast_at(frame, features, target, train_min, capacity_mwh, *, use_models=True):
    issue = frame.at[target, "issue"]
    earlier = frame.loc[(frame.index < target) & (frame.available <= issue)].dropna(subset=["actual"])
    baseline = frame.at[target, "seasonal"]
    if pd.isna(baseline) and not earlier.empty:
        baseline = earlier["actual"].tail(12).median()
    output = {BASELINE: baseline}
    if use_models and len(earlier) >= train_min:
        # Missing entire columns are excluded per fitted split.
        usable = [feature for feature in features if earlier[feature].notna().any()]
        if usable:
            for name, model in regressors().items():
                model.fit(earlier[usable], earlier["actual"])
                output[name] = model.predict(frame.loc[[target], usable])[0]
    return pd.Series(output, dtype=float).clip(0, capacity_mwh)


def _scores(predictions):
    scores = {}
    actual = predictions["actual"]
    for name in predictions.columns.difference(["actual"], sort=False):
        predicted = predictions[name]
        absolute = (actual - predicted).abs()
        scores[name] = {
            "MAE MWh": mean_absolute_error(actual, predicted),
            "RMSE MWh": root_mean_squared_error(actual, predicted),
            "Bias MWh": (predicted - actual).mean(),
            "WAPE %": 100 * absolute.sum() / actual.abs().sum() if actual.abs().sum() else np.nan,
            "Periods": len(actual),
        }
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("Model").sort_values("MAE MWh")


def evaluate(frame, features, target, *, train_min, val_size, test_size, capacity_mwh=None):
    """Refit in date order, choose on validation, score the later untouched block."""
    frame = frame.sort_index()
    if not frame.index.is_unique or target not in frame.index:
        raise ValueError("Forecast table requires unique dates and the requested date.")
    # An operational forecast only evaluates targets with a released actual.
    issue = frame.at[target, "issue"]
    history = frame.loc[(frame.index < target) & (frame.available <= issue)].dropna(subset=["actual"])
    model_names = list(regressors())
    rows = []
    for period in history.tail(val_size + test_size + 2).index:
        prediction = _forecast_at(frame, features, period, train_min, capacity_mwh)
        rows.append(prediction.rename(period))
    predictions = pd.DataFrame(rows)
    if not predictions.empty:
        predictions["actual"] = history["actual"].reindex(predictions.index)
    required = [BASELINE, *model_names]
    comparable = predictions.reindex(columns=[*required, "actual"]).dropna()
    ready = len(comparable) >= val_size + test_size
    if ready:
        usable = comparable.tail(val_size + test_size)
        first_test_issue = frame.at[usable.index[-test_size], "issue"]
        validation_rows = usable.iloc[:-test_size]
        # Exclude validation targets whose labels would still have been unpublished
        # at the start of the test window. They cannot influence model choice.
        validation_rows = validation_rows.loc[frame.loc[validation_rows.index, "available"].le(first_test_issue)]
        ready = len(validation_rows) >= max(4, val_size // 2)
    if ready:
        validation = _scores(validation_rows)
        selected = str(validation.index[0])
        test_predictions = usable.tail(test_size)
        test = _scores(test_predictions)
        calibration = (validation_rows["actual"] - validation_rows[selected]).abs()
        # Split out the historic error scale. Dependence/revisions can affect coverage.
        error = float(calibration.quantile(0.90, interpolation="higher"))
    else:
        validation = pd.DataFrame()
        selected = BASELINE
        predictions = predictions.reindex(columns=[BASELINE, "actual"]).dropna()
        test_predictions = predictions.tail(test_size) if len(predictions) >= 4 else predictions.iloc[:0]
        test = _scores(test_predictions) if not test_predictions.empty else pd.DataFrame()
        error = np.nan
    forecast = _forecast_at(frame, features, target, train_min, capacity_mwh, use_models=ready)
    central = float(forecast[selected])
    lower = max(central - error, 0) if np.isfinite(error) else np.nan
    upper = central + error
    if capacity_mwh is not None:
        upper = min(upper, capacity_mwh)
    return Evaluation(forecast, validation, test, predictions, test_predictions, selected, lower, upper)
