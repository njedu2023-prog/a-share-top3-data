"""DC30 only. Gate acquisition on a fresh main snapshot and route one dated handoff."""
import datetime as dt
import os
from pathlib import Path
import re
import sys

from dc30_exit_archive import TZ, day, fetchj, load_day


def session_flag(archive, d):
    for path in sorted((archive / "calendar").glob("????????.json"), reverse=True):
        if path.stem > d:
            continue
        cal = fetchj(path)
        if cal.get("exchange") != "SSE" or cal.get("provider") != "trade_cal":
            continue
        for row in cal["days"]:
            if row["cal_date"] == d and str(row["is_open"]) in ("0", "1"):
                return int(row["is_open"])
    return None


def daily_hashes(raw, d, now):
    meta = fetchj(raw / d[:4] / d / "_meta.json", {})
    if meta.get("resolved_trade_date") != d:
        raise ValueError("no matching daily snapshot")
    stamp = dt.datetime.strptime(meta["generated_at_bj"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ)
    minimum = dt.datetime.combine(day(d), dt.time(18, 50), TZ)
    if not minimum <= stamp <= now:
        raise ValueError("snapshot predates 18:50 Beijing or has a future timestamp")
    return load_day(raw, d, ("daily", "stk_limit", "stock_basic"))[1]


def verified(raw, archive, d, hashes):
    pool = fetchj(archive / "pools" / (d + ".json"), {})
    cal = fetchj(archive / "calendar" / (d + ".json"), {})
    if not (cal.get("provider") == "trade_cal" and cal.get("exchange") == "SSE"
            and pool.get("complete") is True and pool.get("unresolved") == []
            and pool.get("D") == cal.get("D") == d and pool.get("timing") == "PRE_ENTRY"):
        return False
    opened = [x["cal_date"] for x in cal["days"] if str(x["is_open"]) == "1"]
    if opened != [d, cal["T"], cal["U"]] or opened != [d, pool["T"], pool["U"]]:
        return False
    window = fetchj(archive / "window_calendar" / (d + ".json"), {})
    sessions = window.get("sessions", [])
    if len(sessions) < 2 or sessions[-1] != d:
        return False
    prev = sessions[-2]
    old = load_day(raw, prev, ("daily", "stk_limit"))[1]
    if pool.get("input_hashes") != {prev: old, d: hashes}:
        raise ValueError("archived input fingerprint mismatch; preserve frozen evidence")
    return True


def scanned(archive, d):
    # BLOCKED and known non-fills are real observations. Do not wait for liquidation.
    for path in (archive / "calendar").glob("????????.json"):
        if path.stem >= d:
            continue
        cal = fetchj(path)
        if cal["U"] < d:
            older = fetchj(archive / "coverage" / path.name, {})
            if older.get("still_tracking") and d not in older.get("per_session", {}):
                return False
        if d not in (cal["T"], cal["U"]):
            continue
        cohort = fetchj(archive / "pools" / path.name, {})
        if not cohort.get("complete"):
            return False
        if d == cal["T"]:
            rec = fetchj(archive / "research_coverage" / path.name, {})
            if (rec.get("D") != path.stem or rec.get("T") != d
                    or rec.get("codes") != cohort["codes"] or not isinstance(rec.get("missing"), list)):
                return False
        if d == cal["U"]:
            rec = fetchj(archive / "coverage" / path.name, {})
            states = rec.get("per_session", {}).get(d, {})
            if (rec.get("D") != path.stem or rec.get("U") != d
                    or set(states) != set(cohort["codes"])
                    or any(not row.get("state") or type(row.get("known_nonfill")) is not bool
                           for row in states.values())):
                return False
    return True


def plan(env, source, archive, now):
    now = now.astimezone(TZ)
    today = now.strftime("%Y%m%d")
    event = env["EVENT"]
    target = env.get("REQUESTED", "") if event == "workflow_dispatch" else ""
    if event == "push":
        title = (env.get("HEAD_MESSAGE", "").splitlines() or [""])[0]
        check = re.fullmatch(r"dc30-schedule-check: ([0-9]{8})", title)
        if check:
            target = check[1]
            day(target)
            if not verified(source / "data/raw", archive, target,
                            daily_hashes(source / "data/raw", target, now)) or not scanned(archive, target):
                raise ValueError("cannot verify archived session")
            return "verify", target
        if not title.startswith("dc30-archive-recover:"):
            return "test", ""
        match = re.fullmatch(r"dc30-archive-recover: ([0-9]{8})", title)
        if not match:
            raise ValueError("invalid archive recovery date")
        target = match[1]
        marker = source / "ops/dc30-archive-recovery" / (target + ".json")
        if fetchj(marker, {}).get("signal_date") != target:
            raise ValueError("archive recovery request mismatch")
    d = target or today
    day(d)
    if d > today:
        raise ValueError("future cutoff")
    if d == today and now.time() < dt.time(18, 50):
        if target:
            raise ValueError("too early for D, 18:50 Beijing required")
        return "outside-window", d
    if session_flag(archive, d) == 0:
        return "closed", d
    raw = source / "data/raw"
    try:
        hashes = daily_hashes(raw, d, now)
    except (KeyError, ValueError, OSError) as exc:
        if target:
            raise
        print("::warning::" + d + " waiting for verified daily snapshot: " + str(exc))
        return "waiting-data", d
    if verified(raw, archive, d, hashes) and scanned(archive, d):
        return "already-archived", d
    return "capture", d


def main():
    source = Path("source")
    archive = Path("archive/data/dc30_exit_archive")
    now = dt.datetime.now(TZ)
    if sys.argv[1] == "plan":
        action, d = plan(os.environ, source, archive, now)
        print(now.isoformat(), action, d)
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print("action=" + action, "cutoff=" + d, sep="\n", file=out)
    else:
        d = os.environ["ASOF"]
        raw = source / "data/raw"
        if not verified(raw, archive, d, daily_hashes(raw, d, now)) or not scanned(archive, d):
            raise SystemExit("Incomplete DC30 archive: no automatic dispatch for " + d)
        print(d, "verified after archive publication")


if __name__ == "__main__":
    main()
