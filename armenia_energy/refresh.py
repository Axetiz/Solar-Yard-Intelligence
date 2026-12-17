"""Refresh browser, regulator and weather datasets with a per-source audit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
from urllib.parse import urlsplit

from filelock import FileLock
import pandas as pd
import requests

from .browser import HAMC, LAKE_SEVAN, PSRC, chromium, lake_sevan_release, render, report_index, weather_cards
from .common import DATA, atomic_write, cached_table, http_session, local_today, utc_now, write_table
from .generation import update_report
from .weather import POINTS, update_archive


def _append(data_dir, name, additions, keys):
    old = cached_table(name, data_dir, dtype=str)
    rows = pd.concat([old, additions.astype(str)], ignore_index=True)
    rows = rows.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)
    # Pandas nullable values must remain empty in the persisted tables.
    rows = rows.replace({"nan": None, "<NA>": None, "None": None})
    write_table(data_dir / name, rows)
    return len(rows)


def _psrc_index(data_dir, start_year, stamp):
    # Try the public document before launching the browser. PSRC sometimes serves
    # an HTML shell, in which case the rendered page is still necessary.
    origins = (PSRC, PSRC.replace("://www.", "://", 1))
    errors = []
    tls_failed = set()
    for url in origins:
        try:
            with http_session() as session:
                response = session.get(url, timeout=(5, 12))
                response.raise_for_status()
                reports = report_index(response.text, start_year)
            atomic_write(data_dir / "raw" / "browser" / f"psrc-{stamp}.html", response.content)
            return reports
        except requests.exceptions.SSLError as exc:
            tls_failed.add(url)
            errors.append(f"{urlsplit(url).hostname}: {exc}")
        except (requests.RequestException, ValueError) as exc:
            errors.append(str(exc))
    for url in origins:
        if url in tls_failed:
            continue
        try:
            with chromium() as browser:
                html = render(browser, url, (
                    'section.content .inner-wrap p:has-text("Հիմնական բնութագրեր")',
                ))
            reports = report_index(html, start_year)
            atomic_write(data_dir / "raw" / "browser" / f"psrc-{stamp}.html", html.encode())
            return reports
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError("PSRC index check failed. " + " | ".join(errors))


def _weather_start(known, point, first, end, full):
    dates = pd.DatetimeIndex(pd.to_datetime(known.loc[known.point.eq(point), "date"])).sort_values()
    if full or dates.empty:
        return first
    dates = dates[(dates >= first) & (dates <= end)]
    if dates.empty:
        return first
    missing = pd.date_range(first, dates[-1]).difference(dates)
    overlap = max(first, dates[-1] - pd.Timedelta(days=30))
    return min(overlap, missing[0]) if not missing.empty else overlap


def _refresh(data_dir, start_year, full, recent_quarters):
    start_time = utc_now()
    stamp = start_time.strftime("%Y%m%dT%H%M%S%fZ")
    outcomes = []

    def record(source, status, details):
        outcomes.append({"source": source, "status": status, "details": str(details)})

    reports = []
    try:
        reports = _psrc_index(data_dir, start_year, stamp)
        record("PSRC index", "ok", f"{len(reports)} quarterly links, latest {reports[-1].slug}")
    except Exception as exc:
        record("PSRC index", "error", exc)

    today = local_today()
    try:
        with chromium() as browser:
            try:
                html = render(browser, HAMC, (".whether-slide .whether-information",))
                captured = utc_now()
                atomic_write(data_dir / "raw" / "browser" / f"hamc-{stamp}.html", html.encode())
                rows = weather_cards(html, captured)
                rows = rows.loc[pd.to_datetime(rows.valid_date).ge(today)]
                if rows.empty:
                    raise ValueError("Regional weather cards only cover past dates.")
                _append(data_dir, "hamc_forecasts.csv", rows, ["captured_at_utc", "valid_date", "region", "daypart"])
                record("HAMC weather cards", "ok", f"{len(rows)} cards, {rows.region.nunique()} regions")
            except Exception as exc:
                record("HAMC weather cards", "error", exc)
            try:
                html = render(browser, LAKE_SEVAN, (
                    '.sevan-volume-info-title:text-matches("[0-9]{2}-[0-9]{2}-[0-9]{4}")',
                ))
                rows = lake_sevan_release(html)
                atomic_write(data_dir / "raw" / "browser" / f"lake-sevan-{stamp}.html", html.encode())
                observed = rows["date"].iat[0]
                previous = cached_table("lake_sevan_daily.csv", data_dir, dtype=str)
                fields = ["hrazdan_channel_release_million_m3", "arpa_sevan_inflow_million_m3"]
                current = previous.loc[previous.date.eq(observed), fields].apply(pd.to_numeric)
                if current.empty or not current.iloc[-1].eq(rows[fields].iloc[0]).all():
                    _append(data_dir, "lake_sevan_daily.csv", rows, ["date"])
                lag = (today - pd.Timestamp(observed)).days
                record("HAMC Lake Sevan", "retained" if lag > 3 else "ok",
                       f"Bulletin observation for {observed} ({lag} days behind)")
            except Exception as exc:
                record("HAMC Lake Sevan", "error", exc)
    except Exception as exc:
        record("Chromium", "error", exc)

    generation = cached_table("generation_monthly.csv", data_dir)
    existing_quarters = set(generation["quarter"])
    if recent_quarters is None:
        latest_year = max((report.year for report in reports), default=0)
        recent = {report.slug for report in reports if report.year >= latest_year - 1}
    else:
        recent = {report.slug for report in reports[-recent_quarters:]} if recent_quarters else set()
    selected = [
        report for report in reports
        if full or report.slug in recent or report.slug not in existing_quarters
    ]
    if reports and len(selected) < len(reports):
        record("PSRC archive", "retained", f"{len(reports) - len(selected)} cached quarters reused")

    def get_report(report):
        with http_session() as session:
            return update_report(report, session, data_dir)

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {report: pool.submit(get_report, report) for report in selected}
        updates = []
        for report, future in jobs.items():
            try:
                frame = future.result()
                updates.append(frame)
                record(report.slug, "ok", f"{len(frame)} validated measurements")
            except Exception as exc:
                status = "retained" if report.slug in existing_quarters else "gap"
                record(report.slug, status, exc)
        if updates:
            fresh = pd.concat(updates, ignore_index=True)
            _append(data_dir, "generation_monthly.csv", fresh, ["series_id", "month"])

    first = pd.Timestamp(f"{start_year}-01-01")
    known = cached_table("weather_daily.csv", data_dir)
    additions = []
    for point, coordinates in POINTS.items():
        end = today - pd.Timedelta(days=6)
        start = _weather_start(known, point, first, end, full)
        if start > end:
            record(f"ERA5 {point}", "retained", "archive is already current")
            continue
        try:
            with http_session() as session:
                rows = update_archive(point, coordinates, start, end, session, data_dir)
            rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
            additions.append(rows)
            latest = rows["date"].max()
            lag = (end - pd.Timestamp(latest)).days
            record(f"ERA5 {point}", "retained" if lag > 2 else "ok",
                   f"{len(rows)} complete days, through {latest}")
        except Exception as exc:
            record(f"ERA5 {point}", "retained", exc)
    if additions:
        _append(data_dir, "weather_daily.csv", pd.concat(additions), ["point", "date"])

    audit = pd.DataFrame(outcomes).assign(started_at_utc=start_time.isoformat())
    write_table(data_dir / "refresh_log.csv", audit)
    return audit


def refresh(data_dir=DATA, *, start_year=2018, full=False, recent_quarters=None):
    """Rebuild overlapping windows, preserve last valid data, and return source statuses."""
    data_dir = Path(data_dir)
    if not 2003 <= start_year <= local_today().year:
        raise ValueError("start_year must fall inside the PSRC reporting archive.")
    if recent_quarters is not None and recent_quarters < 0:
        raise ValueError("recent_quarters must be nonnegative.")
    data_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(data_dir / ".refresh.lock", timeout=120):
        # Playwright's sync API needs a thread without IPython's running async loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_refresh, data_dir, start_year, full, recent_quarters).result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--full", action="store_true", help="Re-download all reports and archive data.")
    args = parser.parse_args()
    audit = refresh(args.data_dir, start_year=args.start_year, full=args.full)
    print(audit.to_string(index=False, max_colwidth=100))
    return int(audit.status.isin({"error", "gap"}).any())


if __name__ == "__main__":
    raise SystemExit(main())
