"""
SentinX - download worldwide ACLED monthly counts (one CSV per year) from the UN Humanitarian Data Exchange.

No login needed. Source: https://data.humdata.org/dataset/hdx-hapi-conflict-event
Use is subject to ACLED's Terms of Use and Attribution Policy: https://acleddata.com/terms-of-use/

Files that already downloaded correctly are skipped, so it is safe to re-run after a failure.

Usage (from repo root):
    python pipeline/download_acled_hdx.py
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

API = "https://data.humdata.org/api/3/action/package_show?id=hdx-hapi-conflict-event"
OUT_DIR = Path("data/raw/acled_hdx")
YEARS = range(2010, 2026)


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "python-data-pipeline"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main() -> int:
    """Return the number of years still missing (0 = complete)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [y for y in YEARS if not (OUT_DIR / f"{y}.csv").exists()]
    if not todo:
        print("All years already downloaded")
        return 0
    try:
        resources = json.loads(get(API))["result"]["resources"]
    except Exception as e:
        print(f"HDX is not answering ({e}); try again later")
        return len(todo)
    urls = {int(m[1]): r["url"] for r in resources if (m := re.search(r"\((\d{4})\)", r["name"]))}

    missing = 0
    for y in todo:
        try:
            body = get(urls[y])
            # during maintenance HDX answers "200 OK" with an HTML page, so check the content itself
            if b"location_code" not in body[:300]:
                raise ValueError("got a web page instead of a CSV (site maintenance?)")
            tmp = OUT_DIR / f"{y}.part"
            tmp.write_bytes(body)
            tmp.replace(OUT_DIR / f"{y}.csv")
            print(f"{y}: {len(body) / 1e6:.0f} MB", flush=True)
        except Exception as e:
            missing += 1
            print(f"{y}: FAILED - {e}", flush=True)
    return missing


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
