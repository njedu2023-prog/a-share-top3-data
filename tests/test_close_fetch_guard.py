import json
import os
import re
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scripts import guard_close_fetch as guard


DAY = "20261221"
ROOT = Path(__file__).resolve().parents[1]
DATED = Path("data/raw/2026") / DAY
LATEST = Path("data/latest")
EVENING = datetime(2026, 12, 21, 19, 11, tzinfo=guard.BJ)
LATE = datetime(2026, 12, 22, 2, 19, tzinfo=guard.BJ)


def snapshot(base, n=2, minutes=("09:31:00", "15:00:00"), missing=0):
    root = base / DATED
    (root / guard.MINUTES).mkdir(parents=True)
    codes = [f"{i:06d}.SZ" for i in range(n)]
    for table in (*guard.CORE, "limit_stage"):
        (root / (table + ".csv")).write_text("trade_date,ts_code\n" + "".join(
            f"{DAY},{c}\n" for c in codes))
    (root / "intraday_features.csv").write_text("trade_date,ts_code,has_minute_data\n" +
        "".join(f"{DAY},{c},{int(i >= missing)}\n" for i, c in enumerate(codes)))
    for i, code in enumerate(codes):
        (root / guard.MINUTES / (code + ".csv")).write_text("ts_code,trade_time,close\n" +
            "".join(f"{code},2026-12-21 {t},8.23\n" for t in minutes if i >= missing))
    (root / "_meta.json").write_text(json.dumps({
        "jobs": [{"key": name, "status": "ok", "rows": n} for name in guard.CORE],
        "generated_at_bj": "2026-12-21 19:11:37",
        "resolved_trade_date": DAY, "intraday_features": {"ok": True},
        "minute": {"ok": True, "symbols_requested": n, "symbols_success": n - missing},
    }))
    shutil.copytree(root, base / LATEST)


def contents(base):
    return {p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()}


class CloseGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "root"
        self.stage = Path(tmp.name) / "stage"
        self.root.mkdir()
        self.clock = patch.object(guard, "now_bj", return_value=EVENING)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def test_every_cron_is_bound_to_the_expected_beijing_day(self):
        yml = (ROOT / ".github/workflows/daily_fetch.yml").read_text()
        entries = re.findall(r'- cron: "([^"]+)"', yml)
        self.assertEqual(len(set(entries)), 15)
        for i in range(1, 6):
            for m, h in [(7, 9), (32, 9), (7, 10)]:
                cron = f"{m} {h} * * {i}"
                self.assertIn(cron, entries)
                start = EVENING.replace(day=20 + i, hour=h+8, minute=m)
                self.assertEqual(guard.target_date(start, "", cron), start.strftime("%Y%m%d"))
                self.assertIsNone(guard.target_date(start.replace(hour=16), "", cron))
                self.assertIsNone(guard.target_date(start.replace(day=21+i), "", cron))

    def test_late_schedule_does_not_touch_either_directory(self):
        snapshot(self.root, n=166)
        before = contents(self.root)
        with patch.object(Path, "cwd", return_value=self.root), patch.object(guard, "now_bj", return_value=LATE), \
             patch.object(guard, "is_open") as calendar, patch.dict(os.environ, {"TRADE_DATE": "", "FETCH_SCHEDULE": "7 9 * * 1"}):
            guard.main()
            calendar.assert_not_called()
        self.assertEqual(contents(self.root), before)

    def test_complete_reuse_including_explicit_1910_dispatch(self):
        snapshot(self.root)
        with patch.object(Path, "cwd", return_value=self.root), patch.object(guard, "collect") as call, \
             patch.object(guard, "is_open", return_value=True), patch.dict(os.environ, {"TRADE_DATE": DAY, "FETCH_SCHEDULE": ""}):
            guard.main()
            with patch.object(guard, "now_bj", return_value=LATE):
                guard.main()
            call.assert_not_called()

    def test_closed_day_does_not_roll_back_to_previous_session(self):
        with patch.object(Path, "cwd", return_value=self.root), patch.object(guard, "collect") as call, \
             patch.object(guard, "is_open", return_value=False), patch.dict(os.environ, {"TRADE_DATE": DAY, "FETCH_SCHEDULE": ""}):
            guard.main()
            call.assert_not_called()

    def test_prior_day_cannot_replace_latest(self):
        snapshot(self.stage)
        guard.publish(self.root, self.stage, DAY, True)
        self.assertTrue((self.root / DATED / "_meta.json").exists())
        self.assertFalse((self.root / LATEST).exists())

    def test_reject_header_only_batch(self):
        snapshot(self.root, n=166)
        snapshot(self.stage, n=166, missing=166)
        before = contents(self.root)
        with self.assertRaises(ValueError):
            guard.publish(self.root, self.stage, DAY, False)
        self.assertEqual(contents(self.root), before)

    def test_loss_of_one_bar_is_not_hidden_by_symbol_totals(self):
        snapshot(self.root)
        snapshot(self.stage, minutes=("09:31:00",))
        before = contents(self.root)
        with self.assertRaisesRegex(ValueError, "shrink"):
            guard.publish(self.root, self.stage, DAY, False)
        self.assertEqual(contents(self.root), before)

    def test_same_day_fill_succeeds(self):
        snapshot(self.root, missing=1)
        snapshot(self.stage)
        guard.publish(self.root, self.stage, DAY, False)
        self.assertEqual(contents(self.root), contents(self.stage))

    def test_wrong_raw_date_rejected(self):
        snapshot(self.stage)
        (self.stage / DATED / "daily.csv").write_text("ts_code,trade_date\n000001.SZ,20261218\n")
        with self.assertRaisesRegex(ValueError, "session"):
            guard.publish(self.root, self.stage, DAY, False)
        self.assertFalse(contents(self.root))

    def test_midnight_during_capture_rejected(self):
        snapshot(self.stage)
        with patch.object(guard, "now_bj", return_value=LATE), self.assertRaises(ValueError):
            guard.publish(self.root, self.stage, DAY, False)
        self.assertFalse(contents(self.root))
