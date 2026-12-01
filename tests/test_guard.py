import json

import pytest

from lob import guard

DAYS = [f"20{y}-{m:02d}-01" for y in (25, 26) for m in range(1, 13)][:23]


def test_split_rule_n23():
    s = guard.split_days(DAYS)
    assert len(s["train"]) == 16 and s["val"] == DAYS[16:18] and s["test"] == DAYS[18:]
    assert s["last_val_date"] == DAYS[17]


def _setup(tmp_path):
    guard.write_split_once(DAYS, tmp_path)
    return guard.load_split(tmp_path)


def test_guard_blocks_test_day_without_freeze(tmp_path):
    s = _setup(tmp_path)
    guard.assert_loadable(s["train"][0], tmp_path, tmp_path)
    guard.assert_loadable(s["val"][-1], tmp_path, tmp_path)
    with pytest.raises(guard.GuardError):
        guard.assert_loadable(s["test"][0], tmp_path, tmp_path)
    with pytest.raises(guard.GuardError):  # a month published later is a test day
        guard.assert_loadable("2027-01-01", tmp_path, tmp_path)


def test_guard_freeze_hashes(tmp_path):
    s = _setup(tmp_path)
    art = tmp_path / "model.pt"
    art.write_bytes(b"weights")
    fr = dict(rule=s["rule"], last_val_date=s["last_val_date"],
              hashes={"model.pt": guard.sha256_file(art)})
    (tmp_path / "freeze.json").write_text(json.dumps(fr))
    guard.assert_loadable(s["test"][0], tmp_path, tmp_path)
    art.write_bytes(b"changed")
    with pytest.raises(guard.GuardError):
        guard.assert_loadable(s["test"][0], tmp_path, tmp_path)


def test_split_is_write_once(tmp_path):
    guard.write_split_once(DAYS, tmp_path)
    again = guard.write_split_once(DAYS + ["2026-12-01"], tmp_path)  # new later month: split unchanged
    assert again["train"] == guard.split_days(DAYS)["train"]
    with pytest.raises(guard.GuardError):
        guard.write_split_once(["2024-12-01"] + DAYS, tmp_path)
