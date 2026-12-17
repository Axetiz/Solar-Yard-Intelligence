# Solar Yard Intelligence

Machine learning and energy modeling for Armenian solar and hydropower generation.

The monthly pipeline predicts reported generation in **MWh** per plant, cascade, or reporting group. It compares **K-Nearest Neighbors**, **Random Forest**, and **Gradient Boosting** with a seasonal baseline. Its 22 candidate features combine calendar information, released generation, and lagged weather. Backtesting refits in date order and selects models by validation MAE.

The project also includes a daily PV estimator, a five-year seasonal weather scenario model for solar planning, and a hydro calculation driven by turbine conditions and operating hours.

## Run the bundled example

From the repository root with Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_example.py
python -m unittest discover -s armenia_energy/tests
```

The example uses a frozen public-data snapshot. It prints monthly forecasts and test metrics, short-range solar energy in kWh, day-11 sunlight scenarios, and a daily hydro scenario. Generation observations in the bundled snapshot extend through June 2026.

## Project files

| File | Purpose |
|---|---|
| `armenia_energy/monthly.py` | Monthly feature engineering and issuing forecasts |
| `armenia_energy/models.py` | Regressors, seasonal benchmark, and chronological validation |
| `armenia_energy/refresh.py` | PSRC and HAMC collection, historical weather refresh, and validation |
| `armenia_energy/weather.py`, `physics.py`, `daily.py` | Daily weather, PV conversion, metered-site workflows, and hydro scenarios |
| `armenia_energy/planning_weather.py` | Longer-range seasonal weather ensemble |
| `armenia_energy/collect_planning_weather.py`, `build_planning_weather.py` | Collection and fitting for the regional weather artifact |

## Refresh the input data

```bash
python -m playwright install chromium
python -m armenia_energy.refresh
```

The refresh writes validated tables and a per-source audit under the ignored `energy_data/` folder. Use `load_monthly()` to read the refreshed tables. The example explicitly uses the bundled snapshot for reproducibility. Browser system dependencies may need installation on Linux. Poppler's `pdftotext` supports extraction from older PSRC reports.

### Data sources

- [Armenia PSRC electricity reports](https://www.psrc.am/contents/fields/electric_energy/el_energy_reports)
- [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) and [weather forecasts](https://open-meteo.com/en/docs)
- [Armenia Hydrometeorology and Monitoring Center](https://meteomonitoring.am/en/web)
- [NOAA surface observations](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) and [Iowa Environmental Mesonet station observations](https://mesonet.agron.iastate.edu/request/download.phtml)
