"""Publish the two close-of-day collectors as a single, date-bound snapshot."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BJ = ZoneInfo("Asia/Shanghai")
CORE = ("daily", "daily_basic", "stk_limit", "stock_basic", "stk_auction", "limit_list_d")
MINUTES = Path("minute/1min")


def now_bj():
    return datetime.now(BJ)


def target_date(now: datetime, requested: str, schedule: str) -> str | None:
    today = now.strftime("%Y%m%d")
    if schedule:
        valid = {f"{m} {h} * * {now.isoweekday()}": (h + 8, m)
                 for h, m in ((9, 7), (9, 32), (10, 7))}
        if now.isoweekday() > 5 or schedule not in valid or (now.hour, now.minute) < valid[schedule]:
            return None
        if requested:
            raise ValueError("A schedule cannot override its session")
    day = requested or today
    if len(day) != 8 or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day or day > today:
        raise ValueError("Expected an exact non-future YYYYMMDD")
    if day == today and now.hour < 15:
        return None
    return day


def is_open(day):
    import tushare as ts
    calendar = ts.pro_api(os.environ["TUSHARE_TOKEN"]).trade_cal(
        exchange="SSE", start_date=day, end_date=day)
    if calendar is None or len(calendar) != 1 or str(calendar.iloc[0]["cal_date"]) != day:
        raise ValueError("SSE calendar is missing or ambiguous")
    flag = int(calendar.iloc[0]["is_open"])
    if flag not in (0, 1):
        raise ValueError("Invalid SSE session")
    return flag == 1


def meta(root):
    return json.loads((root / "_meta.json").read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def coverage(root: Path, day: str):
    """Compare actual symbols and minute timestamps, not only metadata totals."""
    available = {}
    for table in (*CORE, "limit_stage", "intraday_features"):
        path = root / (table + ".csv")
        symbols = set()
        if path.exists():
            for row in rows(path):
                code = row["ts_code"]
                if not code or (table != "stock_basic" and row.get("trade_date") != day):
                    raise ValueError(f"Invalid symbol/session in {path}")
                if table != "intraday_features" or row.get("has_minute_data") == "1":
                    symbols.add(code)
        available[table] = symbols
    prefix = datetime.strptime(day, "%Y%m%d").strftime("%Y-%m-%d ")
    for path in (root / MINUTES).glob("*.csv"):
        timestamps = set()
        for row in rows(path):
            stamp = row["trade_time"]
            if (row["ts_code"] != path.stem or not stamp.startswith(prefix)
                    or stamp in timestamps or not row.get("close")):
                raise ValueError(f"Invalid minute row in {path}")
            timestamps.add(stamp)
        if timestamps:
            available[path.name] = timestamps
    return available


def validate(root, day, historical=False):
    info = meta(root)
    if info["resolved_trade_date"] != day:
        raise ValueError("Resolved date does not match the requested trading day")
    generated = datetime.strptime(info["generated_at_bj"], "%Y-%m-%d %H:%M:%S")
    if not historical and (generated.strftime("%Y%m%d") != day or generated.hour < 15):
        raise ValueError("Snapshot is not from the requested close")
    data = coverage(root, day)
    if not all(data[key] for key in CORE if key != "limit_list_d"):
        raise ValueError("Empty required close table")
    # A zero-limit session is legal, an API failure is not evidence of one.
    jobs = {j["key"]: j for j in info["jobs"]}
    for key in ("daily", "daily_basic", "stk_limit"):
        if jobs[key]["status"] != "ok" or jobs[key]["rows"] != len(data[key]):
            raise ValueError(f"Invalid close receipt for {key}")
    if jobs["limit_list_d"]["status"] not in ("ok", "ok_empty"):
        raise ValueError("Close limit pool unavailable")
    minute = info["minute"]
    if historical and minute.get("skip_reason"):
        return data, False
    symbols = {key[:-4] for key in data if key.endswith(".csv")}
    count = minute["symbols_requested"]
    if (minute.get("skip_reason") or not minute.get("ok") or
            (count and not symbols) or len(symbols) != minute["symbols_success"]
            or symbols != data["intraday_features"] or not info["intraday_features"]["ok"]):
        raise ValueError("Incomplete or inconsistent minute evidence")
    complete = (len(symbols) == count and data["limit_list_d"] <= symbols
                and (not data["limit_list_d"] or bool(data["limit_stage"])))
    return data, complete


def collect(root, tmp, day):
    # Preserve the provider's prior-close lookup even when collecting in isolation.
    year = Path("data/raw") / day[:4]
    previous = sorted(p for p in (root / year).glob("????????") if p.name < day)
    for prior in previous[-10:]:
        if (prior / "daily.csv").is_file():
            target = tmp / year / prior.name
            target.mkdir(parents=True)
            shutil.copyfile(prior / "daily.csv", target / "daily.csv")
    for script in ("fetch_daily_snapshots.py", "build_limit_stage.py"):
        subprocess.run([sys.executable, str(root / "scripts" / script)], cwd=tmp,
                       env=dict(os.environ, TRADE_DATE=day), check=True)


def publish(root, tmp, day, historical):
    dated = Path("data/raw") / day[:4] / day
    latest = Path("data/latest")
    candidate, complete = validate(tmp / dated, day, historical)
    targets = [dated] if historical else [dated, latest]
    if not historical:
        mirror, _ = validate(tmp / latest, day)
        if (candidate != mirror or meta(tmp / dated) != meta(tmp / latest)
                or now_bj().strftime("%Y%m%d") != day):
            raise ValueError("Session changed or raw/latest disagree")
    for rel in targets:
        old = root / rel
        if not old.exists():
            continue
        if rel == latest:
            previous = meta(old)["resolved_trade_date"]
            if previous > day:
                raise ValueError("Cannot move latest backwards")
            if previous < day:
                continue
        for key, before in coverage(old, day).items():
            if not before <= candidate.get(key, set()):
                raise ValueError(f"Existing {key} coverage would shrink in {rel}")
    # The workflow only stages Git changes when this entire process succeeds.
    for rel in targets:
        for old in (root / rel / MINUTES).glob("*.csv"):
            if not (tmp / rel / MINUTES / old.name).exists():
                old.unlink()
        shutil.copytree(tmp / rel, root / rel, dirs_exist_ok=True)
    print(f"Published {day} with {len(candidate['intraday_features'])} minute symbols, complete={complete}")


def main():
    root = Path.cwd()
    now = now_bj()
    schedule = os.environ.get("FETCH_SCHEDULE", "")
    day = target_date(now, os.environ.get("TRADE_DATE", "").strip(), schedule)
    if not day:
        print("No writes: late schedule or outside the closing session")
        return
    dated = root / "data/raw" / day[:4] / day
    latest = root / "data/latest"
    historical = day < now.strftime("%Y%m%d")
    if historical and dated.exists():
        print(f"No writes: historical snapshot {day} already exists")
        return
    if dated.exists() and (latest / "_meta.json").exists() and meta(latest)["resolved_trade_date"] == day:
        try:
            raw, complete = validate(dated, day)
            current, current_complete = validate(latest, day)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            print(f"Recheck incomplete snapshot: {exc}")
        else:
            if complete and current_complete and current == raw and meta(latest) == meta(dated):
                print(f"Reusing verified close snapshot for {day}")
                return
    if not is_open(day):
        print(f"No writes: SSE closed on {day}")
        return
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        collect(root, tmp, day)
        publish(root, tmp, day, historical)


if __name__ == "__main__":
    main()
