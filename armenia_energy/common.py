"""Shared time, storage and network conventions."""
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo
import os

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

YEREVAN = ZoneInfo("Asia/Yerevan")
SAMPLE = Path(__file__).with_name("sample")
DATA = Path(__file__).resolve().parents[1] / "energy_data"
HEADERS = {"User-Agent": "ArmeniaEnergyLab/1.0 (research; public data)"}


def local_today():
    return pd.Timestamp(datetime.now(YEREVAN).date())


def utc_now():
    return pd.Timestamp.now(tz="UTC")


def http_session():
    retry = Retry(total=2, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    session.headers.update(HEADERS)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def atomic_write(path, content):
    """Publish one complete file, even if an update is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(content)
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def write_table(path, frame):
    atomic_write(path, frame.to_csv(index=False).encode("utf-8"))


def cached_table(name, data_dir=DATA, **kwargs):
    path = Path(data_dir) / name
    return pd.read_csv(path if path.exists() else SAMPLE / name, **kwargs)
