"""Regression checks for unit conversion, local dates and release-time features."""
from io import StringIO
import json
import unittest

import numpy as np
import pandas as pd

from armenia_energy.browser import lake_sevan_release
from armenia_energy.common import SAMPLE
from armenia_energy.daily import MeterSite, _daily_weather, hydro_scenario, load_meter
from armenia_energy.monthly import load_monthly, monthly_features
from armenia_energy.weather import SolarSite, solar_forecast


class PipelineTests(unittest.TestCase):
    def test_lake_release_requires_a_valid_observation_date(self):
        html = """<div class="sevan-volume-info-container">
          <div class="sevan-volume-info-title">{date}</div>
          <div class="sevan-volume-info-content">
            <div class="sevan-volume-info-content-text">Hrazdan HPP channel (million m³)</div>
            <div class="sevan-volume-info-content-info">daily 0.15 sum 31</div>
          </div>
          <div class="sevan-volume-info-content">
            <div class="sevan-volume-info-content-text">Arpa-Sevan aqueduct (million m³)</div>
            <div class="sevan-volume-info-content-info">daily 0.09 sum 70</div>
          </div>
        </div>"""
        fixed = "2026-12-05T17:41:00Z"
        with self.assertRaisesRegex(ValueError, "observation date"):
            lake_sevan_release(html.format(date=""), captured=fixed)
        record = lake_sevan_release(html.format(date="04-12-2026"), captured=fixed)
        self.assertEqual(record.at[0, "date"], "2026-12-04")
        self.assertEqual(record.at[0, "hrazdan_channel_release_million_m3"], 0.15)

    def test_regulator_hydro_series_reconcile(self):
        generation, _ = load_monthly(SAMPLE)
        pivot = generation.pivot(index="month", columns="series_id", values="energy_mwh")
        components = pivot[["sevan_hrazdan", "vorotan", "small_hydro"]]
        self.assertEqual(components.dropna().shape[0], 102)
        np.testing.assert_allclose(pivot["reported_hydro"], components.sum(axis=1))

    def test_monthly_features_exclude_unreleased_energy_and_target_weather(self):
        generation, weather = load_monthly(SAMPLE)
        target = pd.Timestamp("2026-09-01")
        before, features = monthly_features(generation, weather, "solar_fleet", target)
        issue = before.at[target, "issue"]
        unreleased = before.loc[before.available.gt(issue)].index
        generation.loc[generation.month.isin(unreleased), "energy_mwh"] = 1_000_000_000
        weather.loc[weather.date.ge(issue), "solar_mj_m2"] = 143.0
        after, _ = monthly_features(generation, weather, "solar_fleet", target)
        pd.testing.assert_series_equal(before.loc[target, features], after.loc[target, features])

    def test_solar_integrates_complete_local_days(self):
        recorded = json.loads((SAMPLE / "solar_yerevan.json").read_text())
        hourly, daily = solar_forecast(SolarSite(), start="2026-12-06", payload=recorded["weather"])
        self.assertEqual(len(hourly), 72)
        self.assertEqual(hourly.interval_start.min(), pd.Timestamp("2026-12-06"))
        self.assertEqual(hourly.interval_end.max(), pd.Timestamp("2026-12-09"))
        self.assertAlmostEqual(daily.energy_kwh.sum(), hourly.average_ac_kw.sum())
        self.assertTrue(hourly.average_ac_kw.between(0, 5).all())

    def test_fixed_lead_weather_uses_endpoint_and_rejects_partial_day(self):
        times = pd.date_range("2026-11-01", "2026-11-03", freq="h")
        dates = times.strftime("%Y-%m-%dT%H:%M").tolist()
        hourly = {
            "time": dates,
            "shortwave_radiation_previous_day2": [0.0] * len(times),
            "precipitation_previous_day2": [0.0] * len(times),
            "snowfall_previous_day2": [0.0] * len(times),
            "temperature_2m_previous_day2": [5.0] * len(times),
        }
        hourly["precipitation_previous_day2"][24] = 2.0  # Midnight ends November 1.
        hourly["precipitation_previous_day2"][30] = None  # November 2 is incomplete.
        packet = {
            "timezone": "Asia/Yerevan",
            "hourly_units": {
                "shortwave_radiation_previous_day2": "W/m²",
                "precipitation_previous_day2": "mm",
                "snowfall_previous_day2": "cm",
                "temperature_2m_previous_day2": "°C",
            },
            "hourly": hourly,
        }
        result = _daily_weather(packet, 1, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-02"))
        self.assertEqual(list(result.index), [pd.Timestamp("2026-11-01")])
        self.assertEqual(result.iloc[0].precip_mm, 2.0)

    def test_meter_conflicts_and_hydro_capacity(self):
        site = MeterSite("Example", "hydro", 40.1, 44.5, 10)
        csv = StringIO("date,energy_kwh\n2026-11-01,60\n2026-11-01,62\n")
        with self.assertRaisesRegex(ValueError, "consistent"):
            load_meter(csv, site)
        meter = load_meter(StringIO(
            "date,energy_kwh,available_at\n2026-11-01,78,2026-11-02T05:00:00Z\n"
        ), site, now="2026-11-02T10:00:00Z")
        self.assertEqual(meter.actual.iloc[0], 0.078)
        self.assertEqual(meter.available.iloc[0], pd.Timestamp("2026-11-02T09:00"))
        scenario = hydro_scenario(pd.DataFrame({
            "date": ["2026-12-06"], "turbine_flow_m3_s": [5], "operating_hours": [10],
        }), capacity_kw=10, head_m=50)
        self.assertEqual(scenario.estimated_kwh.iloc[0], 100)


if __name__ == "__main__":
    unittest.main()
