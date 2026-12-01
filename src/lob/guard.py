"""Binance day split and the test-day guard.

Split rule (CLAUDE.md, Decisions 3): earliest round(0.7 N) days = train, next 2 = val, all later
days = test. The split is written once to results/binance_split.json; any day not listed as
train/val (including months published later) is a test day.

A test day may only be loaded (parsed) once results/freeze.json exists and every hash it records
still matches the file on disk.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .common import ROOT, RESULTS, dump_json

SPLIT_RULE = "train = earliest round(0.7*N) days; val = next 2 days; test = all later days"
N_VAL = 2


class GuardError(RuntimeError):
    pass


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def split_days(days: list[str]) -> dict:
    days = sorted(days)
    n = len(days)
    n_train = round_half_up(0.7 * n)
    if n_train + N_VAL >= n:
        raise GuardError(f"{n} days leave no test days")
    train, val, test = days[:n_train], days[n_train:n_train + N_VAL], days[n_train + N_VAL:]
    return dict(rule=SPLIT_RULE, n_days=n, days=days, train=train, val=val, test=test,
                last_val_date=val[-1])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_split_once(days: list[str], results_dir: Path = RESULTS) -> dict:
    """Write the split the first time; afterwards only check it is unchanged for its days."""
    path = Path(results_dir) / "binance_split.json"
    new = split_days(days)
    if path.exists():
        old = json.loads(path.read_text())
        if old["days"] != new["days"][: len(old["days"])]:
            raise GuardError("available days changed in a way that alters the frozen split")
        return old
    dump_json(new, path)
    return new


def load_split(results_dir: Path = RESULTS) -> dict:
    path = Path(results_dir) / "binance_split.json"
    if not path.exists():
        raise GuardError(f"{path} missing: run scripts/tardis_download.py first")
    return json.loads(path.read_text())


def verify_freeze(results_dir: Path = RESULTS, root: Path = ROOT) -> dict:
    """Return the freeze manifest if it exists and all recorded hashes match; else raise."""
    results_dir = Path(results_dir)
    path = results_dir / "freeze.json"
    if not path.exists():
        raise GuardError("results/freeze.json does not exist: test days are locked")
    fr = json.loads(path.read_text())
    split = load_split(results_dir)
    if fr.get("rule") != split["rule"] or fr.get("last_val_date") != split["last_val_date"]:
        raise GuardError("freeze.json rule/last_val_date disagree with binance_split.json")
    hashes = fr.get("hashes") or {}
    if not hashes:
        raise GuardError("freeze.json records no hashes")
    for rel, digest in hashes.items():
        p = Path(root) / rel
        if not p.exists() or sha256_file(p) != digest:
            raise GuardError(f"freeze hash mismatch for {rel}")
    return fr


def is_test_day(day: str, results_dir: Path = RESULTS) -> bool:
    split = load_split(results_dir)
    return day not in split["train"] and day not in split["val"]


def assert_loadable(day: str, results_dir: Path = RESULTS, root: Path = ROOT) -> None:
    if is_test_day(day, results_dir):
        verify_freeze(results_dir, root)
