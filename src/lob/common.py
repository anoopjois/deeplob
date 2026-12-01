"""Shared helpers: paths, seeding, device, git hash, config/result writing, test log."""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
CHECKPOINTS = ROOT / "checkpoints"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device():
    import torch

    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def git_hash() -> str:
    """Current commit hash, suffixed with '-dirty' if tracked files have uncommitted changes."""
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except subprocess.CalledProcessError:
        return "no-commit"
    # results/ is excluded: scripts rewrite their own outputs, which says nothing about the code
    dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", ".", ":(exclude)results"], cwd=ROOT) != 0
    return h + ("-dirty" if dirty else "")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def dump_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_default) + "\n")
    tmp.replace(path)
    return path


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def save_config(out_path: Path, config: dict) -> Path:
    """Save a script's config next to its outputs (out_path is the main output file)."""
    out_path = Path(out_path)
    cfg = dict(config, git_hash=git_hash(), time=now_utc())
    return dump_json(cfg, out_path.with_name(out_path.stem + ".config.json"))


def write_result_json(name: str, obj: dict, config: dict) -> Path:
    """Write results/<name>.json and results/<name>.config.json."""
    path = RESULTS / f"{name}.json"
    dump_json(obj, path)
    save_config(path, config)
    return path


def append_test_log(entry: dict) -> None:
    rec = dict(time=now_utc(), git_hash=git_hash(), **entry)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "test_log.jsonl", "a") as f:
        f.write(json.dumps(rec, default=_default) + "\n")
