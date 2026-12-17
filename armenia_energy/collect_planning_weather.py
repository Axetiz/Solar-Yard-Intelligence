"""Fetch immutable source files used to build and verify the long-range solar model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from gzip import compress, decompress
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from .common import YEREVAN
from .weather import ARCHIVE

ZONE = YEREVAN.key

SITES = (
    ("Yerevan airport", 40.1473, 44.3959, 865, "35394699999"),
    ("Gyumri airport", 40.7500, 43.8500, 1524, "35394899999"),
    ("Sevan", 40.55, 44.97, 1930, None),
    ("Vanadzor", 40.81, 44.49, 1370, None),
    ("Goris", 39.51, 46.34, 1400, None),
    ("Meghri", 38.90, 46.24, 610, None),
    ("Aparan", 40.59, 44.36, 1890, None),
    ("Jermuk", 39.84, 45.67, 2080, None),
)
FIELDS = {
    "temperature_2m": ("°C", -65, 60),
    "relative_humidity_2m": ("%", 0, 100),
    "dew_point_2m": ("°C", -85, 60),
    "cloud_cover": ("%", 0, 100),
    "cloud_cover_low": ("%", 0, 100),
    "wind_speed_10m": ("km/h", 0, 250),
    "rain": ("mm", 0, 400),
    "snowfall": ("cm", 0, 150),
    "direct_normal_irradiance": ("W/m²", 0, 1500),
    "diffuse_radiation": ("W/m²", 0, 1200),
    "shortwave_radiation": ("W/m²", 0, 1500),
}
NOAA = "https://noaa-global-hourly-pds.s3.amazonaws.com"


def ranges(start, end):
    while start <= end:
        stop = min(end, date(start.year, 12, 31))
        yield start, stop
        start = stop + timedelta(days=1)


def years_before(day, years):
    return day.replace(year=day.year-years, day=28 if (day.month, day.day) == (2, 29) else day.day)


def _fetch(url, path, json_source):
    if path.exists():
        return
    for delay in (0, 2, 8):
        sleep(delay)
        try:
            with urlopen(url, timeout=45) as response:
                content = response.read()
            if json_source and not json.loads(content).get("hourly"):
                raise ValueError("Missing hourly weather")
            if not json_source and not content.startswith((b'"STATION","DATE"', b"station,valid,vsby,wxcodes")):
                raise ValueError("Missing station data")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(compress(content, mtime=0))
            tmp.replace(path)
            return
        except (OSError, ValueError) as error:
            last_error = error
    print(f"Unavailable {path.name}: {last_error}", flush=True)


def collect(root, end):
    root.mkdir(parents=True, exist_ok=True)
    # Download whole calendar years as reusable blocks. Training trims the edges.
    start = date(end.year - 5, 1, 1)
    jobs = []
    for index, (_, lat, lon, _, station) in enumerate(SITES):
        for first, last in ranges(start, end + timedelta(days=1)):
            query = urlencode({"latitude": lat, "longitude": lon, "start_date": first, "end_date": last,
                               "hourly": ",".join(FIELDS), "models": "era5", "timezone": ZONE})
            jobs.append((f"{ARCHIVE}?{query}", root / f"era5-{index}-{first}-{last}.json.gz", True))
            if station and first.year <= 2025:
                jobs.append((f"{NOAA}/{first.year}/{station}.csv",
                             root / f"noaa-{station}-{first.year}{'-' + str(end) if first.year == end.year else ''}.csv.gz", False))
        if station and end >= date(2025, 9, 1):
            icao = "UDYZ" if index == 0 else "UDSG"
            for first, last in ranges(date(2025, 9, 1), end + timedelta(days=1)):
                # End date is exclusive at this endpoint.
                after = last + timedelta(days=1)
                query = urlencode([("station", icao), ("data", "vsby"), ("data", "wxcodes"),
                    ("year1", first.year), ("month1", first.month), ("day1", first.day),
                    ("year2", after.year), ("month2", after.month), ("day2", after.day),
                    ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("elev", "no"),
                    ("missing", "empty"), ("trace", "empty"), ("direct", "no"),
                    ("report_type", 3), ("report_type", 4)])
                jobs.append((f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{query}",
                             root / f"iem-{station}-{first}-{last}.csv.gz", False))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda job: _fetch(*job), jobs))


def payloads(root, index, start, end):
    for first, last in ranges(date(end.year - 5, 1, 1), end + timedelta(days=1)):
        path = root / f"era5-{index}-{first}-{last}.json.gz"
        if not path.exists():
            raise ValueError(f"Missing {path.name}. Run the collector to try again.")
        yield json.loads(decompress(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("energy_data/weather_planning"))
    parser.add_argument("--end", type=date.fromisoformat,
                        default=datetime.now(ZoneInfo(ZONE)).date() - timedelta(days=7))
    args = parser.parse_args()
    collect(args.root, args.end)


if __name__ == "__main__":
    main()
