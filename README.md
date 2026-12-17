Remqrques:
Supervised by Avetisyan Varazdat and Baghdasaryan Varuzhan

# Solar Yard Intelligence

Machine learning for solar and hydropower forecasting in Armenia.

[![Open in Colab]([https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Axetiz/Solar-Yard-Intelligence/blob/main/notebooks/Solar-Yard-Intelligence.ipynb](https://colab.research.google.com/drive/1HOBjmncOE4aRuBazYWKts3DRbyJ_0kr_?usp=sharing))
[![Live AWS app](https://img.shields.io/badge/Live%20AWS%20app-Solar%20Yard-187C70)](https://d3h3pafnyk7hau.cloudfront.net/)

![Monthly model pipeline from PSRC reports and weather, through 22 features and four estimators, to monthly energy forecasts.](docs/images/model-pipeline.png)

## Models and outputs

| Model | How it estimates monthly generation |
|---|---|
| **Seasonal baseline** | Uses the same month last year when its value is available, with a recent median as fallback. |
| **K-Nearest Neighbors** | Uses a distance-weighted average of five similar historical months after scaling the features. |
| **Random Forest** | Averages predictions from 60 regression trees to estimate monthly MWh. |
| **Gradient Boosting** | Adds shallow trees sequentially with Huber loss to improve the fit. |

The model fits on earlier, released observations and evaluates on later months. This solar fleet holdout shows where the benchmark beat the learned models.

![Solar fleet holdout MAE in GWh per month: seasonal baseline 13.19, Gradient Boosting 14.92, KNN 15.82, and Random Forest 16.69.](docs/images/solar-model-comparison.png)

The project also includes a daily PV estimator, a seasonal weather scenario model for longer-range solar planning, and a hydro calculation driven by turbine conditions and operating hours. Try the calculator and browse public data on the [live AWS site](https://d3h3pafnyk7hau.cloudfront.net/).

## Run in Colab

Open the [model walkthrough in Colab](https://colab.research.google.com/github/Axetiz/Solar-Yard-Intelligence/blob/main/notebooks/Solar-Yard-Intelligence.ipynb). Use **Code → Download ZIP** on this repository, then select the ZIP when the notebook's setup cell prompts for it. The [notebook is also available directly in this repository](notebooks/Solar-Yard-Intelligence.ipynb).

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
