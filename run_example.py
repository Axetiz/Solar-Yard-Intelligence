"""Run the monthly, solar, and hydro examples against the bundled snapshot."""
from datetime import date, timedelta
import json

import pandas as pd

from armenia_energy.common import SAMPLE
from armenia_energy.daily import hydro_scenario
from armenia_energy.monthly import forecast_monthly, load_monthly
from armenia_energy.planning_weather import forecast_planning
from armenia_energy.weather import SolarSite, solar_forecast


def main():
    generation, weather = load_monthly(SAMPLE)
    monthly, evaluations = forecast_monthly(generation, weather, target="2027-01-01")
    print("Monthly generation forecasts (MWh)")
    print(monthly[["name", "selected_model", "selected_mwh"]].round(1).to_string(index=False))
    print("\nReported solar fleet holdout")
    print(evaluations["solar_fleet"].test.round(2).to_string())

    site = SolarSite()
    packet = json.loads((SAMPLE / "solar_yerevan.json").read_text())
    _, daily = solar_forecast(site, start="2026-12-06", days=3, payload=packet["weather"])
    print("\nYerevan 5 kWp solar estimate")
    print(daily[["date", "energy_kwh"]].round({"energy_kwh": 2}).to_string(index=False))

    issue = date(2026, 12, 6)
    target = issue + timedelta(days=11)
    settings = {"latitude": site.latitude, "longitude": site.longitude,
                "tilt": site.tilt_deg, "direction": site.compass_deg}
    scenarios, summary = forecast_planning([target], issue, settings)[target]
    print(f"\nDay-11 weather planning for {target}")
    print(f"{len(scenarios)} scenarios | {summary['horizontal_sunlight_kwh_m2']:.2f} kWh/m² median horizontal sunlight")

    schedule = pd.DataFrame({"date": ["2026-12-06"], "turbine_flow_m3_s": [2.0], "operating_hours": [10]})
    hydro = hydro_scenario(schedule, capacity_kw=1000, head_m=45, efficiency=0.86)
    print("\nHydropower operating scenario")
    print(hydro[["date", "estimated_kwh"]].round({"estimated_kwh": 2}).to_string(index=False))


if __name__ == "__main__":
    main()
