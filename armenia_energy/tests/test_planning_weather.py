"""Check the planning model boundary, safety fallback and physical constraints."""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from gzip import open as gzip_open
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import unittest

from armenia_energy.build_planning_weather import balanced_mae, fill_short, station_fog
from armenia_energy.planning_weather import forecast_planning, neighbors, seasonal_slot
from armenia_energy.solar_geometry import panel_sun, sun_hours

TODAY = date(2026, 12, 6)
INPUT = {"technology": "solar", "latitude": 40.1473, "longitude": 44.3959, "tilt": 30,
         "direction": 180, "panels": 10, "panel_watts": 500}


class PlanningWeatherTests(unittest.TestCase):
    def test_bundled_artifact_yields_hourly_scenarios(self):
        target = TODAY + timedelta(days=11)
        settings = {"latitude": 40.1473, "longitude": 44.3959, "tilt": 30, "direction": 180}
        scenarios, details = forecast_planning([target], TODAY, settings)[target]
        self.assertGreaterEqual(len(scenarios), 12)
        self.assertTrue(all(len(day) == 24 for day in scenarios))
        self.assertGreater(details["horizontal_sunlight_kwh_m2"], 0)

    def test_missing_values_interpolate_only_short_bounded_gaps(self):
        self.assertEqual(fill_short([None, 0, None, None, 3, None]), [None, 0, 1, 2, 3, None])
        self.assertEqual(fill_short([1, None, None, None, 5]), [1, None, None, None, 5])

    def test_training_cutoff_prevents_future_weather_from_entering_an_ensemble(self):
        days = [TODAY + timedelta(days=offset) for offset in range(-2, 3)]
        site = {"days": [[day.isoformat()] for day in days], "ordinals": [day.toordinal() for day in days],
                "slots": list(map(seasonal_slot, days))}
        self.assertEqual(len(neighbors(site, TODAY, TODAY, "recent")), 3)
        self.assertEqual(neighbors(site, TODAY, TODAY - timedelta(days=1), "same_day"), [])

    def test_year_balanced_ensemble_shares_scenarios_across_years(self):
        dates = [date(year, 12, day) for year in range(2022, 2026) for day in range(5, 31)]
        site = {"days": [[day.isoformat()] for day in dates], "ordinals": [day.toordinal() for day in dates],
                "slots": list(map(seasonal_slot, dates))}
        cases = neighbors(site, date(2026, 12, 17), TODAY, "year_balanced")
        counts = Counter(row[0][:4] for row in cases)
        self.assertEqual(len(cases), 35)
        self.assertEqual(len(counts), 4)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_balanced_mae_gives_each_site_and_season_equal_influence(self):
        winter = {"site": "A", "day": date(2025, 1, 1), "actual": 0, "baseline": 0}
        summer = {"site": "B", "day": date(2025, 7, 1), "actual": 0, "baseline": 10}
        self.assertEqual(balanced_mae([winter]*50 + [summer]), 5)

    def test_station_labels_distinguish_daylight_fog_from_night_fog(self):
        day = date(2026, 12, 17)
        # UTC starts four hours before the local date; fog appears in the final local hour.
        midnight = datetime(2026, 12, 16, 20, tzinfo=timezone.utc)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "iem-test-2026.csv.gz"
            with gzip_open(path, "wt") as stream:
                stream.write("station,valid,vsby,wxcodes\n")
                for hour in range(24):
                    timestamp = midnight + timedelta(hours=hour)
                    stream.write(f"ZZZZ,{timestamp:%Y-%m-%d %H:%M},1,{'FG' if hour == 23 else ''}\n")
            self.assertEqual(station_fog(Path(directory), "test", 40.1473, 44.3959)[day], (1, 0))

    def test_horizontal_solar_geometry_clips_night_and_preserves_diffuse_light(self):
        geometry = sun_hours(TODAY, INPUT["latitude"], INPUT["longitude"])
        self.assertEqual(panel_sun(geometry[0], 500, 500, 30, 180), 0)
        daytime = [point for point in geometry if point[0] > .15]
        self.assertGreater(median(panel_sun(point, 0, 60, 30, 180) for point in daytime), 0)
        for point in daytime:
            self.assertAlmostEqual(panel_sun(point, 700, 60, 0, 180), point[0] * 700 + 60)


if __name__ == "__main__":
    unittest.main()
