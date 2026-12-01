"""Probe available Tardis first-of-month days, write the split once, download raw files (bytes only).

Usage: .venv/bin/python scripts/tardis_download.py [--start 2025-01-01] [--seed 0]
Writes results/binance_split.json (write-once) and results/tardis_download.json.
"""
from __future__ import annotations

import argparse
import time

from lob import guard, tardis
from lob.common import seed_everything, write_result_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)

    days = tardis.available_days(args.start)
    print(f"available days: {len(days)} ({days[0]} .. {days[-1]})", flush=True)
    split = guard.write_split_once(days)
    print(f"split: train {len(split['train'])}, val {split['val']}, last val {split['last_val_date']}", flush=True)

    files, t0 = [], time.time()
    for day in days:
        for kind in tardis.KINDS:
            p = tardis.download(kind, day)
            files.append(dict(kind=kind, day=day, bytes=p.stat().st_size,
                              sha256=guard.sha256_file(p), path=str(p.relative_to(tardis.RAW.parent.parent))))
            print(f"{kind} {day}: {files[-1]['bytes'] / 1e6:.1f} MB  ({time.time() - t0:.0f} s)", flush=True)
    write_result_json("tardis_download", dict(days=days, files=files,
                                              total_bytes=sum(f["bytes"] for f in files)),
                      dict(vars(args), script="tardis_download.py"))


if __name__ == "__main__":
    main()
