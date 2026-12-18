import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from dc30_exit_archive import TZ, load_day
from dc30_schedule import plan


D, T, U = "20261218", "20261221", "20261222"
PREV, EARLIER = "20261217", "20261216"
CODES = ["000001.SZ", "600001.SH"]
NOW = dt.datetime(2026, 12, 18, 20, 15, tzinfo=TZ)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.archive = Path(tmp.name) / "archive"
        self.raw = self.source / "data/raw"

    def decision(self, event="schedule", now=NOW, **fields):
        return plan(dict(EVENT=event, **fields), self.source, self.archive, now)

    def put(self, group, date, value):
        write_json(self.archive / group / (date + ".json"), value)

    def snapshot(self, date, stamp=None):
        folder = self.raw / date[:4] / date
        folder.mkdir(parents=True, exist_ok=True)
        data = {
            "daily": "ts_code,trade_date,close\n000001.SZ," + date + ",11.0\n",
            "stk_limit": "ts_code,trade_date,up_limit\n000001.SZ," + date + ",11.0\n",
            "stock_basic": "ts_code,name\n000001.SZ,Example\n",
        }
        for key, content in data.items():
            (folder / (key + ".csv")).write_text(content, encoding="utf-8")
        meta = dict(resolved_trade_date=date, generated_at_bj=stamp or
                    (dt.datetime.strptime(date, "%Y%m%d").strftime("%Y-%m-%d") + " 19:05:00"),
                    jobs=[dict(key=k, rows=1, status="ok") for k in data])
        write_json(folder / "_meta.json", meta)
        return folder

    def calendar(self, d, t, u):
        return dict(D=d, T=t, U=u, exchange="SSE", provider="trade_cal",
                    days=[dict(cal_date=x, is_open=1) for x in (d, t, u)])

    def archived(self):
        self.snapshot(PREV)
        self.snapshot(D)
        old = load_day(self.raw, PREV, ("daily", "stk_limit"))[1]
        new = load_day(self.raw, D, ("daily", "stk_limit", "stock_basic"))[1]
        self.put("calendar", D, self.calendar(D, T, U))
        self.put("window_calendar", D, dict(schema="dc30.window-calendar.v1", provider="trade_cal",
                                            exchange="SSE", D=D, sessions=[EARLIER, PREV, D]))
        self.put("pools", D, dict(D=D, T=T, U=U, complete=True, unresolved=[], codes=CODES,
                                  input_hashes={PREV: old, D: new}, timing="PRE_ENTRY"))

    def prior_cohorts(self):
        for d, t, u in [(PREV, D, T), (EARLIER, PREV, D)]:
            self.put("calendar", d, self.calendar(d, t, u))
            self.put("pools", d, dict(D=d, T=t, U=u, complete=True, unresolved=[], codes=CODES))
        self.t_receipt = dict(D=PREV, T=D, complete=True, missing=[], codes=CODES,
                              expected_minutes=240, observed_at=NOW.isoformat())
        self.u_receipt = dict(D=EARLIER, T=PREV, U=D, complete=False, codes=CODES,
                              still_tracking=[CODES[0]], earlier_unverified=[],
                              per_session={D: {
                                  CODES[0]: dict(state="BLOCKED", file=False, known_nonfill=False),
                                  CODES[1]: dict(state="VERIFIED_OPPORTUNITY", file=True, known_nonfill=True),
                              }})

    def test_early_events_and_explicit_future_date(self):
        early = NOW.replace(hour=18, minute=49)
        for event in ("schedule", "workflow_run"):
            with self.subTest(event=event):
                self.assertEqual(self.decision(event, early), ("outside-window", D))
        for requested in (D, T):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                self.decision("workflow_dispatch", early, REQUESTED=requested)

    def test_missing_wrong_and_incomplete_snapshot(self):
        self.snapshot(PREV)
        self.assertEqual(self.decision(), ("waiting-data", D))
        folder = self.snapshot(D)
        path = folder / "_meta.json"
        meta = json.loads(path.read_text())
        for mutation in ("wrong day", "bad row count", "early snapshot", "future timestamp"):
            with self.subTest(mutation=mutation):
                changed = json.loads(json.dumps(meta))
                if mutation == "wrong day":
                    changed["resolved_trade_date"] = PREV
                elif mutation == "bad row count":
                    changed["jobs"][0]["rows"] = 2
                elif mutation == "early snapshot":
                    changed["generated_at_bj"] = "2026-12-18 18:49:59"
                else:
                    changed["generated_at_bj"] = "2026-12-18 23:59:59"
                write_json(path, changed)
                self.assertEqual(self.decision(), ("waiting-data", D))
        write_json(path, meta)
        (folder / "stk_limit.csv").unlink()
        self.assertEqual(self.decision(), ("waiting-data", D))

    def test_only_official_calendar_can_confirm_closure(self):
        cal = self.calendar(EARLIER, PREV, T)
        cal["days"].insert(2, dict(cal_date=D, is_open=0))
        self.put("calendar", EARLIER, dict(cal, provider="unverified"))
        self.assertEqual(self.decision(), ("waiting-data", D))
        self.put("calendar", EARLIER, cal)
        self.assertEqual(self.decision(), ("closed", D))

    def test_late_ready_data_and_next_day_dated_recovery(self):
        self.snapshot(PREV)
        self.snapshot(D)
        self.assertEqual(self.decision("workflow_run"), ("capture", D))
        next_morning = NOW + dt.timedelta(hours=13)
        self.assertEqual(self.decision("schedule", next_morning),
                         ("outside-window", "20261219"))
        self.assertEqual(self.decision("workflow_dispatch", next_morning, REQUESTED=D),
                         ("capture", D))

    def test_push_routing_and_required_recovery_marker(self):
        self.snapshot(PREV)
        self.snapshot(D)
        self.assertEqual(self.decision("push", HEAD_MESSAGE="ordinary code update"), ("test", ""))
        title = "dc30-archive-recover: " + D
        path = self.source / "ops/dc30-archive-recovery" / (D + ".json")
        for bad_title in ("dc30-archive-recover: invalid", title):
            with self.subTest(title=bad_title), self.assertRaises(ValueError):
                self.decision("push", HEAD_MESSAGE=bad_title)
        write_json(path, {"signal_date": PREV})
        with self.assertRaises(ValueError):
            self.decision("push", HEAD_MESSAGE=title)
        write_json(path, {"signal_date": D})
        self.assertEqual(self.decision("push", HEAD_MESSAGE=title), ("capture", D))

    def test_skip_requires_due_receipts_then_preserves_blocked_and_nonfill(self):
        self.archived()
        self.prior_cohorts()
        title = "dc30-schedule-check: " + D
        self.assertEqual(self.decision(), ("capture", D))
        with self.assertRaises(ValueError):
            self.decision("push", HEAD_MESSAGE=title)
        self.put("research_coverage", PREV, self.t_receipt)
        self.assertEqual(self.decision(), ("capture", D))
        self.put("coverage", EARLIER, self.u_receipt)
        self.assertEqual(self.decision(), ("already-archived", D))
        self.assertEqual(self.decision("push", HEAD_MESSAGE=title), ("verify", D))
        del self.u_receipt["per_session"][D][CODES[1]]
        self.put("coverage", EARLIER, self.u_receipt)
        self.assertEqual(self.decision(), ("capture", D))

    def test_normal_t_and_u_require_dated_stock_evidence(self):
        self.archived()
        self.prior_cohorts()
        states = self.u_receipt["per_session"][D]
        for code in CODES:
            states[code] = dict(state="VERIFIED_OPPORTUNITY", file=True, known_nonfill=False)
        self.u_receipt.update(complete=True, still_tracking=[])
        self.put("coverage", EARLIER, self.u_receipt)
        self.put("research_coverage", PREV, dict(self.t_receipt, D=EARLIER))
        self.assertEqual(self.decision(), ("capture", D))
        self.put("research_coverage", PREV, self.t_receipt)
        self.assertEqual(self.decision(), ("already-archived", D))
        self.put("coverage", EARLIER, dict(self.u_receipt, D=PREV))
        self.assertEqual(self.decision(), ("capture", D))
        states[CODES[0]] = {}
        self.put("coverage", EARLIER, self.u_receipt)
        self.assertEqual(self.decision(), ("capture", D))

    def test_older_deferred_position_requires_current_session_receipt(self):
        self.archived()
        old = "20261215"
        self.put("calendar", old, self.calendar(old, EARLIER, PREV))
        blocked = dict(state="BLOCKED", file=False, known_nonfill=False)
        receipt = dict(D=old, T=EARLIER, U=PREV, codes=[CODES[0]], complete=False,
                       still_tracking=[CODES[0]], per_session={PREV: {CODES[0]: blocked}})
        self.put("coverage", old, receipt)
        self.assertEqual(self.decision(), ("capture", D))
        receipt["per_session"][D] = {CODES[0]: blocked}
        self.put("coverage", old, receipt)
        self.assertEqual(self.decision(), ("already-archived", D))

    def test_changed_current_or_previous_fingerprint_blocks_duplicate(self):
        for date in (D, PREV):
            with self.subTest(date=date):
                self.archived()
                path = self.raw / date[:4] / date / "daily.csv"
                path.write_text(path.read_text().replace("11.0", "10.9"))
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    self.decision()
