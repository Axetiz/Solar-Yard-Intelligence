"""Parse actual monthly generation from the PSRC main indicators reports."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit
import unicodedata

import numpy as np
from openpyxl import load_workbook
import pandas as pd
from pypdf import PdfReader

from .browser import Report
from .common import atomic_write, utc_now

MONTHS = (
    "հունվար", "փետրվար", "մարտ", "ապրիլ", "մայիս", "հունիս",
    "հուլիս", "օգոստոս", "սեպտեմբեր", "հոկտեմբեր", "նոյեմբեր", "դեկտեմբեր",
)
SERIES = {
    "sevan_hrazdan": ("Sevan–Hrazdan Cascade", "hydro", "cascade"),
    "vorotan": ("Vorotan Cascade", "hydro", "cascade"),
    "small_hydro": ("Small hydropower plants", "hydro", "fleet"),
    "solar_fleet": ("PSRC solar plants up to 30 MW", "solar", "fleet"),
    "masrik_1": ("Masrik-1", "solar", "plant"),
    "reported_hydro": ("PSRC reported hydro total", "hydro", "sum"),
}
REQUIRED = {"sevan_hrazdan", "vorotan", "small_hydro", "solar_fleet"}
# Some historical links change. PSRC publishes an alternative 2024 Q1 file at this
# path. Its year, month headers and generation rows still pass the usual checks.
ALTERNATE_PATHS = {"2024-Q1": ("2024/Ardir_1.pdf",)}
PDF_LINE = re.compile(r"^\s*(1(?:\.\d+)*)\s+(.+?)\s{2,}(-?\d[\d.,]*(?:\s+-?\d[\d.,]*){3,})\s*$")


def _text(value):
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).strip().lower().split())


def _series(label):
    name = _text(label)
    if "մասրիկ" in name:
        return "masrik_1"
    if name.startswith("փհէկ"):
        return "small_hydro"
    if name.startswith("արևային կայաններ") or name.startswith("արեւային կայաններ"):
        return "solar_fleet"
    if "միջազգային էներգետիկ կորպորացիա" in name:
        return "sevan_hrazdan"
    if "քոնթուր գլոբալ հիդրո կասկադ" in name:
        return "vorotan"
    return None


def _pdf_lines(content):
    # Poppler keeps Armenian glyphs and table columns more consistently. The
    # Python reader supports installs where Poppler is unavailable.
    if shutil.which("pdftotext"):
        result = subprocess.run(
            ["pdftotext", "-f", "1", "-l", "1", "-layout", "-", "-"],
            input=content, capture_output=True, check=True, timeout=20,
        )
        return result.stdout.decode("utf-8")
    return PdfReader(BytesIO(content)).pages[0].extract_text(extraction_mode="layout")


def parse_report(report, content, retrieved_at=None):
    """Read the first section only. The same labels recur for exports and losses."""
    retrieved_at = utc_now() if retrieved_at is None else pd.Timestamp(retrieved_at)
    start_month = 3 * (report.quarter - 1)
    expected_months = MONTHS[start_month:start_month + 3]
    if content.startswith(b"%PDF"):
        lines = _pdf_lines(content)
        header = _text("\n".join(lines.splitlines()[:10])).replace("օգոոտոս", "օգոստոս")
        options = [
            (m[1], m[2], m[3].split()[:4])
            for line in lines.splitlines()
            if (m := PDF_LINE.match(line))
        ]
    elif content.startswith(b"PK"):
        workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
        try:
            cells = list(workbook.active.iter_rows(max_row=80, max_col=7, values_only=True))
        finally:
            workbook.close()
        header = _text(" ".join(str(value) for row in cells[:5] for value in row if value is not None))
        options = [(str(row[0]), row[1], row[2:6]) for row in cells if row[0] is not None]
    else:
        raise ValueError("Report response was neither a PDF nor an XLSX.")

    month_positions = [header.find(month) for month in expected_months]
    if (
        str(report.year) not in header or "մլն կվտժ" not in header
        or min(month_positions) < 0 or month_positions != sorted(set(month_positions))
    ):
        raise ValueError(f"Expected {report.year}, month headers and million kWh for {report.slug}.")

    values = {}
    for code, label, numbers in options:
        series_id = _series(label) if re.fullmatch(r"1(?:\.\d+)+", code) else None
        if series_id is None:
            continue
        if series_id in values:
            raise ValueError(f"Duplicate production row {series_id}.")
        parsed = np.array([float(str(number).replace(",", ".")) for number in numbers])
        if len(parsed) != 4 or not np.isfinite(parsed).all() or min(parsed) < 0:
            raise ValueError(f"Invalid production row {series_id}.")
        if not np.isclose(parsed[:3].sum(), parsed[3], atol=0.21, rtol=0):
            raise ValueError(f"Monthly values do not reconcile with the quarter for {series_id}.")
        # One million kWh = 1,000 MWh. Keep the precision of the original data.
        values[series_id] = (parsed[:3] * 1000).round(6)
    if missing := REQUIRED - values.keys():
        raise ValueError(f"{report.slug} is missing production rows {sorted(missing)}.")
    values["reported_hydro"] = (values["sevan_hrazdan"] + values["vorotan"] + values["small_hydro"]).round(6)
    digest = sha256(content).hexdigest()
    return pd.DataFrame([
        {
            "month": f"{report.year}-{start_month + offset:02d}-01",
            "series_id": series_id,
            "name": SERIES[series_id][0],
            "technology": SERIES[series_id][1],
            "scope": SERIES[series_id][2],
            "energy_mwh": number,
            "quarter": report.slug,
            "source_url": report.url,
            "source_sha256": digest,
            "retrieved_at_utc": retrieved_at.isoformat(),
        }
        for series_id, months in values.items()
        for offset, number in enumerate(months, 1)
    ])


def update_report(report, session, data_dir):
    """Try published link and known origin aliases, preserving valid source bytes."""
    partial = report.url.split(f"/{report.year}/", 1)[0]
    candidates = [report.url, *(f"{partial}/{path}" for path in ALTERNATE_PATHS.get(report.slug, ()))]
    origin = urlsplit(report.url).netloc
    other = "psrc.am" if origin == "www.psrc.am" else "www.psrc.am"
    candidates.extend([url.replace(f"://{origin}/", f"://{other}/", 1) for url in candidates])
    errors = []
    for url in candidates:
        try:
            response = session.get(url, timeout=(8, 22))
            response.raise_for_status()
            frame = parse_report(Report(report.year, report.quarter, url), response.content)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:170]}")
            continue
        ext = ".pdf" if response.content.startswith(b"%PDF") else ".xlsx"
        digest = frame["source_sha256"].iloc[0]
        atomic_write(Path(data_dir) / "raw" / "psrc" / f"{report.slug}-{digest[:16]}{ext}", response.content)
        return frame
    raise ValueError(f"{report.slug} failed all published URL variants. {' | '.join(errors)}")
