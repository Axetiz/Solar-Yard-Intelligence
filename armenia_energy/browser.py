"""Collect rendered public PSRC report links and HAMC regional weather cards."""
from calendar import month_abbr
from contextlib import contextmanager
from dataclasses import dataclass
import os
import re
import shutil
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import pandas as pd
from playwright.sync_api import sync_playwright

from .common import utc_now, YEREVAN

PSRC = "https://www.psrc.am/contents/fields/electric_energy/el_energy_reports"
HAMC = "https://meteomonitoring.am/en/web"
LAKE_SEVAN = HAMC + "/enviromental-monitoring/water-resources-surface-block-lake-sevan"
QUARTERS = {"I": 1, "II": 2, "III": 3, "IV": 4}


@dataclass(frozen=True)
class Report:
    year: int
    quarter: int
    url: str

    @property
    def slug(self):
        return f"{self.year}-Q{self.quarter}"


@contextmanager
def chromium():
    """Use Playwright Chromium, or an installed browser if specified or available."""
    executable = os.environ.get("ENERGY_CHROMIUM")
    if not executable:
        executable = next(
            (path for name in ("chromium", "brave", "google-chrome") if (path := shutil.which(name))),
            None,
        )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, headless=True)
        try:
            yield browser
        finally:
            browser.close()


def render(browser, url, ready_selectors):
    page = browser.new_page()
    try:
        result = page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        if result is None or not result.ok:
            raise ValueError(f"Browser received HTTP {getattr(result, 'status', '?')} from {url}")
        # The initial HTML shell lacks the reports and weather cards.
        for selector in ready_selectors:
            page.locator(selector).first.wait_for(state="attached", timeout=25_000)
        return page.content()
    finally:
        page.close()


def report_index(html, start_year):
    soup = BeautifulSoup(html, "html.parser")
    section = soup.select_one("section.content .inner-wrap")
    if section is None:
        raise ValueError("PSRC report index container is missing.")
    reports = {}
    year = 0
    for element in section.find_all(recursive=False):
        label = element.get_text(" ", strip=True)
        if match := re.fullmatch(r"(20\d{2})\s*թվական", label):
            year = int(match[1])
        if year < start_year or label != "Հիմնական բնութագրեր":
            continue
        table = element.find_next_sibling("table")
        if table is None:
            continue
        for link in table.select("a[href]"):
            heading = re.match(r"(IV|III|II|I)\b", link.get_text(" ", strip=True))
            url = urljoin(PSRC, link["href"])
            parts = urlsplit(url)
            if not heading or parts.scheme != "https" or parts.hostname not in {"psrc.am", "www.psrc.am"}:
                continue
            if not parts.path.lower().endswith((".pdf", ".xlsx")):
                continue
            quarter = QUARTERS[heading[1]]
            report = Report(year, quarter, url)
            if report.slug in reports and reports[report.slug] != report:
                raise ValueError(f"PSRC lists multiple links for {report.slug}.")
            reports[report.slug] = report
    if not reports:
        raise ValueError("No quarterly main-indicator reports were discovered.")
    return sorted(reports.values(), key=lambda item: (item.year, item.quarter))


def weather_cards(html, captured=None):
    captured = utc_now() if captured is None else pd.Timestamp(captured)
    day = captured.tz_convert(YEREVAN).date()
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for card in soup.select(".whether-slide"):
        region = card.select_one(".whether-region-name").get_text(" ", strip=True)
        text_date = card.select_one(".whether-day").get_text(" ", strip=True)
        match = re.search(r"\b([A-Za-z]{3})\s+(\d{1,2})\b", text_date)
        if not match or match[1] not in month_abbr:
            continue
        month = list(month_abbr).index(match[1])
        candidates = [
            pd.Timestamp(year=y, month=month, day=int(match[2])).date()
            for y in (day.year - 1, day.year, day.year + 1)
            if pd.Timestamp(y, month, 1).days_in_month >= int(match[2])
        ]
        if not candidates:
            continue
        target = min(candidates, key=lambda date: abs(date - day))
        for period in card.select(".whether-information"):
            labels = [x.get_text(" ", strip=True) for x in period.select(".whether-info-title")]
            vals = [x.get_text(strip=True) for x in period.select(".whether-info-gradus")]
            if not labels or not vals or labels[0] not in {"Night", "Afternoon", "Evening", "Morning"}:
                continue
            temperatures = [int(value) for value in re.findall(r"-?\d+", vals[0].replace("−", "-"))]
            if len(temperatures) not in {1, 2} or any(abs(x) > 65 for x in temperatures):
                continue
            humidity = re.fullmatch(r"(\d{1,3})\s*%", vals[1]) if len(vals) > 1 else None
            humidity = int(humidity[1]) if humidity and int(humidity[1]) <= 100 else None
            rows.append({
                "captured_at_utc": captured.isoformat(),
                "valid_date": target.isoformat(),
                "region": region,
                "daypart": labels[0],
                "temp_low_c": min(temperatures),
                "temp_high_c": max(temperatures),
                "humidity_pct": humidity,
                "source_url": HAMC,
            })
    if not rows:
        raise ValueError("No valid HAMC forecast cards were found.")
    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def lake_sevan_release(html, captured=None):
    """Read the dated daily channel release and aqueduct inflow in the public bulletin."""
    captured = utc_now() if captured is None else pd.Timestamp(captured)
    soup = BeautifulSoup(html, "html.parser")
    block = soup.select_one(".sevan-volume-info-container")
    if block is None:
        raise ValueError("Lake Sevan bulletin panel is missing.")
    heading = block.select_one(".sevan-volume-info-title")
    measured = pd.to_datetime(heading.get_text(strip=True), format="%d-%m-%Y", errors="raise")
    if pd.isna(measured) or measured.date() > captured.tz_convert(YEREVAN).date():
        raise ValueError("Lake Sevan bulletin is missing a valid observation date.")
    readings = {}
    for card in block.select(".sevan-volume-info-content"):
        label = card.select_one(".sevan-volume-info-content-text").get_text(" ", strip=True)
        values = card.select_one(".sevan-volume-info-content-info").get_text(" ", strip=True)
        match = re.search(r"\bdaily\s+([0-9]+(?:[.,][0-9]+)?)\b", values)
        if not match or "million m³" not in label:
            continue
        if "Hrazdan HPP channel" in label:
            key = "hrazdan_channel_release_million_m3"
        elif "Arpa-Sevan aqueduct" in label:
            key = "arpa_sevan_inflow_million_m3"
        else:
            continue
        value = float(match[1].replace(",", "."))
        if not 0 <= value <= 50 or key in readings:
            raise ValueError("Invalid or conflicting Lake Sevan observation.")
        readings[key] = value
    if len(readings) != 2:
        raise ValueError("Lake Sevan bulletin did not provide both daily water readings.")
    return pd.DataFrame([{
        "date": measured.date().isoformat(), **readings,
        "captured_at_utc": captured.isoformat(), "source_url": LAKE_SEVAN,
    }])
