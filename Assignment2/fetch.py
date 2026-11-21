"""Download the GH Archive hour files of [start, end) (UTC) into gharchive/, keeping in each file only the
lines that scripts/preprocess.py keeps (the cohort's events, selected by its own extract_hour). preprocess.py
reads nothing else from the hour files, so it builds the same tables from these files as from the full ones,
while ~250GB of raw files fit in a few GB. Re-running fetches only the hours not in gharchive/ yet.

  python fetch.py                               # 2025-12-01 00:00 up to 2 hours ago
  python fetch.py 2025-12-01 "2026-11-21 15:00"  # an exact period
"""
import gzip
import sys
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "assignment2/scripts"))
import preprocess as pp  # noqa: E402

OUT = ROOT / "gharchive"
_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", "gharchive-fetch/1.0")]  # GH Archive answers 403 to Python's default agent
urllib.request.install_opener(_opener)


def fetch(name):
    """Download one hour file, keep the cohort's lines, save it under its GH Archive name."""
    raw, part = OUT / f"{name}.raw", OUT / f"{name}.part"
    try:
        urllib.request.urlretrieve(f"https://data.gharchive.org/{name}", raw)  # raises on a short download
        with gzip.open(part, "wb") as f:
            f.writelines(line + b"\n" for line in pp.extract_hour(raw))
        part.rename(OUT / name)
        return None
    except Exception as e:  # 404 = hour missing upstream; anything else is retried by the next run
        return f"{name}: {e}"
    finally:
        raw.unlink(missing_ok=True)


if __name__ == "__main__":
    start = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2025-12-01")
    end = pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 else pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=2)
    OUT.mkdir(exist_ok=True)
    names = [f"{h:%Y-%m-%d}-{h.hour}.json.gz" for h in pd.date_range(start, end, freq="h", inclusive="left")]
    todo = [n for n in names if not (OUT / n).exists()]
    print(f"{len(names)} hours, {len(todo)} to fetch", flush=True)
    cohort = pp.load_cohort(ROOT / "assignment2/scripts/cohort.txt")
    with Pool(24, initializer=pp._init_worker, initargs=(cohort,)) as pool:
        errors = []
        for i, e in enumerate(pool.imap_unordered(fetch, todo), 1):
            errors += [e] if e else []
            if i % 500 == 0:
                print(f"  {i}/{len(todo)}, {len(errors)} failed", flush=True)
    print(f"done, {len(errors)} hours failed (re-run to retry):", *errors, sep="\n  ")
