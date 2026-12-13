"""Minimal Massive REST helper, plus ROOT (the project folder) used by every script.

The API key is read only when an API call is made, from (in order):
  1. the environment variable MASSIVE_API_KEY
  2. ~/.config/fin572/.env   (kept outside the shared Drive folder on purpose)
  3. <project>/.env          (legacy location; do not use in a shared folder)
Scripts that only import ROOT never need the key.

Historical data only: never request anything from the last 15 minutes.
"""
import os
import time
from pathlib import Path

import requests

BASE = "https://api.massive.com"
ROOT = Path(__file__).resolve().parent.parent
KEY_FILES = [Path.home() / ".config" / "fin572" / ".env", ROOT / ".env"]
_SESSION = None


def _load_key():
    key = os.environ.get("MASSIVE_API_KEY")
    if key:
        return key
    for env in KEY_FILES:
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("MASSIVE_API_KEY="):
                    return line.split("=", 1)[1].strip()
    raise RuntimeError("MASSIVE_API_KEY not set (environment variable or ~/.config/fin572/.env)")


def _session():
    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
        _SESSION.headers["Authorization"] = f"Bearer {_load_key()}"
    return _SESSION


def get(path_or_url, params=None, retries=3):
    """GET one page. Returns (status_code, json_or_text)."""
    url = path_or_url if path_or_url.startswith("http") else BASE + path_or_url
    for attempt in range(retries):
        r = _session().get(url, params=params, timeout=60)
        if r.status_code == 429:
            time.sleep(2 ** attempt * 5)
            continue
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.text[:500]
    return r.status_code, r.text[:500]


def get_all(path, params=None, max_pages=1000):
    """Follow next_url pagination and return the concatenated results list."""
    out, url, p = [], path, dict(params or {})
    for _ in range(max_pages):
        status, js = get(url, p)
        if status != 200 or not isinstance(js, dict):
            raise RuntimeError(f"{status}: {js}")
        out.extend(js.get("results") or [])
        url, p = js.get("next_url"), None
        if not url:
            break
    return out
