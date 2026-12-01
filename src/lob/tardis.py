"""Tardis.dev free first-of-month files: probing, downloading (bytes only), guarded parsing."""
from __future__ import annotations

import datetime as dt
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from . import guard
from .common import DATA

BASE = "https://datasets.tardis.dev/v1/binance"
SYMBOL = "BTCUSDT"
KINDS = ("book_snapshot_25", "trades")
RAW = DATA / "tardis"
LEVELS = 10
# FI-2010 column order: per level (ask px, ask sz, bid px, bid sz)
BOOK_COLS = [f"{side}_{q}_{i}" for i in range(1, LEVELS + 1) for side, q in
             (("ask", "px"), ("ask", "sz"), ("bid", "px"), ("bid", "sz"))]
PRICE_IDX = np.array([j for j, c in enumerate(BOOK_COLS) if "_px_" in c])
SIZE_IDX = np.array([j for j, c in enumerate(BOOK_COLS) if "_sz_" in c])
USER_AGENT = "lob-research-client/0.1"


def url(kind: str, day: str) -> str:
    y, m, d = day.split("-")
    return f"{BASE}/{kind}/{y}/{m}/{d}/{SYMBOL}.csv.gz"


def raw_path(kind: str, day: str) -> Path:
    return RAW / kind / f"{day}.csv.gz"


def _request(u: str, start: int = 0, end: int | None = None):
    rng = f"bytes={start}-" + ("" if end is None else str(end))
    req = urllib.request.Request(u, headers={"Range": rng, "User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=60)


def probe(kind: str, day: str) -> int | None:
    """Total file size in bytes, or None if the file is not available (HEAD is not supported)."""
    try:
        with _request(url(kind, day), 0, 0) as r:
            m = re.search(r"/(\d+)$", r.headers.get("Content-Range", ""))
            return int(m.group(1)) if m else None
    except urllib.error.HTTPError:
        return None


def available_days(start: str = "2025-01-01") -> list[str]:
    """First-of-month days from `start` until the first month whose book file is unavailable."""
    days, d = [], dt.date.fromisoformat(start)
    while probe("book_snapshot_25", d.isoformat()) is not None:
        days.append(d.isoformat())
        d = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return days


def download(kind: str, day: str, retries: int = 5) -> Path:
    """Stream raw bytes to disk (resuming a .part file); never decompresses or parses."""
    dest = raw_path(kind, day)
    total = probe(kind, day)
    if total is None:
        raise RuntimeError(f"{kind} {day} not available")
    if dest.exists() and dest.stat().st_size == total:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        try:
            if have < total:
                with _request(url(kind, day), have) as r, open(part, "ab") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            if part.stat().st_size == total:
                part.replace(dest)
                return dest
            if part.stat().st_size > total:
                part.unlink()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed: {kind} {day}")


def parse_book(day: str, cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Guarded parse of one day's book: top 10 levels in FI-2010 order, sorted by exchange time.

    Returns (df, info) where df has ts_us, local_ts_us and BOOK_COLS (float64), and info has
    raw-ordering diagnostics.
    """
    guard.assert_loadable(day)
    cpath = RAW / "parsed" / f"{day}.parquet"
    if cache and cpath.exists():
        t = pq.read_table(cpath)
        meta = {k.decode(): int(v.decode()) for k, v in (t.schema.metadata or {}).items()
                if not k.startswith(b"pandas")}
        return t.to_pandas(), meta
    src = []
    for i in range(LEVELS):
        src += [f"asks[{i}].price", f"asks[{i}].amount", f"bids[{i}].price", f"bids[{i}].amount"]
    conv = pacsv.ConvertOptions(include_columns=["timestamp", "local_timestamp"] + src,
                                column_types={c: pa.float64() for c in src} |
                                {"timestamp": pa.int64(), "local_timestamp": pa.int64()})
    tbl = pacsv.read_csv(raw_path("book_snapshot_25", day), convert_options=conv)
    ts = tbl.column("timestamp").to_numpy()
    data = {"ts_us": ts, "local_ts_us": tbl.column("local_timestamp").to_numpy()}
    for new, old in zip(BOOK_COLS, src):
        data[new] = tbl.column(old).to_numpy()
    df = pd.DataFrame(data)
    d = np.diff(ts)
    info = dict(n_rows_raw=int(len(ts)), n_out_of_order=int((d < 0).sum()),
                n_duplicate_ts=int(len(ts) - len(np.unique(ts))))
    order = np.argsort(ts, kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    if cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        t = pa.Table.from_pandas(df, preserve_index=False)
        t = t.replace_schema_metadata({k: str(v) for k, v in info.items()})
        pq.write_table(t, cpath, compression="zstd")
    return df, info
