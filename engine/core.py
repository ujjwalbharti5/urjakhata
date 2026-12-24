"""UrjaKhata analytics engine.

Five engines on one ledger of 15-minute meter readings:
  1. Ledger        kWh, rupees and kgCO2 per interval, day and month
  2. Baseline/M&V  calendar model of normal consumption (ASHRAE Guideline 14 checks)
  3. Health watch  anomaly detection on baseline residuals + power factor
  4. Tariff        Time-of-Day cost and a constrained load-shift optimiser
  5. Coach         rupee-valued actions for the shop floor
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config as C

# ----------------------------------------------------------------------------
# 1. Load + ledger
# ----------------------------------------------------------------------------

def load_readings(path: str = C.DATA_FILE) -> pd.DataFrame:
    """Read the meter file and return a clean, interval-start-indexed frame."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    stamp = pd.to_datetime(raw["date"], dayfirst=True)
    # Timestamps mark the END of each 15-min interval. The file dates each day's
    # final 00:00 reading with that same day (it is really midnight of the next
    # day), so move those 365 rows forward one day before taking interval starts.
    stamp = stamp.where(~((stamp.dt.hour == 0) & (stamp.dt.minute == 0)), stamp + pd.Timedelta(days=1))
    df = pd.DataFrame({
        "ts": stamp - pd.Timedelta(minutes=C.INTERVAL_MIN),
        "kwh": raw["Usage_kWh"].astype(float),
        "kvarh_lag": raw["Lagging_Current_Reactive.Power_kVarh"].astype(float),
        "kvarh_lead": raw["Leading_Current_Reactive_Power_kVarh"].astype(float),
    })
    df = df.sort_values("ts").reset_index(drop=True)
    return add_derived(df)


def tod_window(hour: pd.Series) -> pd.Series:
    out = pd.Series("night", index=hour.index)
    for name, start, end, _ in C.TOD_WINDOWS:
        out[(hour >= start) & (hour < end)] = name
    return out


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["ts"].dt.hour
    df["slot"] = df["hour"] * 4 + df["ts"].dt.minute // 15          # 0..95
    df["dow"] = df["ts"].dt.dayofweek
    df["weekend"] = (df["dow"] >= 5).astype(int)
    df["date"] = df["ts"].dt.date
    df["month"] = df["ts"].dt.to_period("M").astype(str)
    df["window"] = tod_window(df["hour"])
    mult = {name: m for name, _, _, m in C.TOD_WINDOWS}
    df["rate"] = C.BASE_RATE_INR_PER_KWH * df["window"].map(mult)
    df["inr"] = df["kwh"] * df["rate"]
    df["kgco2"] = df["kwh"] * C.GRID_EF_T_PER_MWH                  # kWh * t/MWh = kg
    hours = C.INTERVAL_MIN / 60
    df["kw"] = df["kwh"] / hours
    df["kva"] = np.sqrt(df["kwh"] ** 2 + (df["kvarh_lag"] - df["kvarh_lead"]).clip(lower=0) ** 2) / hours
    df["pf"] = np.where(df["kva"] > 0, df["kw"] / df["kva"].replace(0, np.nan), 1.0)
    df["pf"] = df["pf"].fillna(1.0).clip(0, 1)
    return df


def ledger_summary(df: pd.DataFrame) -> dict:
    kwh = df["kwh"].sum()
    by_window = df.groupby("window").agg(kwh=("kwh", "sum"), inr=("inr", "sum"))
    pf_weighted = df["kwh"].sum() / df["kva"].mul(C.INTERVAL_MIN / 60).sum()
    return {
        "kwh": round(kwh, 1),
        "mwh": round(kwh / 1000, 1),
        "inr": round(df["inr"].sum(), 0),
        "inr_flat": round(kwh * C.BASE_RATE_INR_PER_KWH, 0),
        "tco2": round(df["kgco2"].sum() / 1000, 1),
        "peak_kw": round(df["kw"].max(), 1),
        "peak_kva": round(df["kva"].max(), 1),
        "pf_energy_weighted": round(float(pf_weighted), 3),
        "by_window": {w: {"kwh": round(r.kwh, 0), "inr": round(r.inr, 0),
                          "share_kwh": round(r.kwh / kwh, 3)}
                      for w, r in by_window.iterrows()},
    }


def monthly_ledger(df: pd.DataFrame) -> list[dict]:
    g = df.groupby("month").agg(kwh=("kwh", "sum"), inr=("inr", "sum"), kgco2=("kgco2", "sum"),
                                peak_kva=("kva", "max"))
    return [{"month": m, "kwh": round(r.kwh, 0), "inr": round(r.inr, 0),
             "tco2": round(r.kgco2 / 1000, 2), "peak_kva": round(r.peak_kva, 0)}
            for m, r in g.iterrows()]


# ----------------------------------------------------------------------------
# 2. Baseline model + ASHRAE Guideline 14 statistics
# ----------------------------------------------------------------------------

FEATURES = ["slot", "dow", "weekend"]
LEVEL_DAYS = 7


def activity_level(df: pd.DataFrame) -> pd.Series:
    """Trailing 7-day mean daily kWh, by day type, known before each day starts.

    Stands in for production volume, which this public dataset does not record.
    In a pilot plant the melt log (tonnes per day) replaces it.
    """
    daily = df.groupby(["date", "weekend"])["kwh"].sum().reset_index()
    daily["level"] = (daily.groupby("weekend")["kwh"]
                      .transform(lambda x: x.shift(1).rolling(LEVEL_DAYS, min_periods=5).mean()))
    daily["level"] = daily.groupby("weekend")["level"].transform(lambda x: x.bfill())
    return df.merge(daily[["date", "level"]], on="date", how="left")["level"].to_numpy()


class Baseline:
    """Normal consumption for this slot, weekday and current activity level.

    prediction = shape(slot, weekday) x trailing activity level.
    Inputs are calendar features plus the plant's own past, never the
    interval being judged, so it is a fair counterfactual for M&V.
    """

    def __init__(self):
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                   max_leaf_nodes=31, random_state=C.RANDOM_SEED)
        self.sigma_by_slot = None
        self.level_ref = {}

    def fit(self, train: pd.DataFrame) -> "Baseline":
        t = train.copy()
        t["level"] = activity_level(t)
        t = t.dropna(subset=["level"])
        self.level_ref = t.groupby("weekend")["level"].mean().to_dict()
        y = t["kwh"] / t["level"] * t["weekend"].map(self.level_ref)
        self.model.fit(t[FEATURES], y)
        pred = self._scaled(t, t["level"].to_numpy())
        tmp = t.assign(resid=t["kwh"].to_numpy() - pred)
        self.sigma_by_slot = tmp.groupby(["weekend", "hour"])["resid"].std().clip(lower=0.5)
        night = (t["hour"] >= 22) | (t["hour"] < 6)
        self.night_floor_kw = float(t.loc[night, "kw"].quantile(0.90))   # learnt once, from training data
        self.pf_ref = float(t.loc[t["kw"] > 80, "pf"].median())
        return self

    def _scaled(self, df: pd.DataFrame, level: np.ndarray) -> np.ndarray:
        shape = self.model.predict(df[FEATURES])
        ref = df["weekend"].map(self.level_ref).to_numpy()
        return np.clip(shape * level / ref, 0, None)

    def predict(self, df: pd.DataFrame, level: np.ndarray | None = None) -> np.ndarray:
        if level is None:
            level = activity_level(df) if "level" not in df else df["level"].to_numpy()
        level = np.where(np.isnan(level), df["weekend"].map(self.level_ref).to_numpy(), level)
        return self._scaled(df, level)

    def sigma(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([df["weekend"], df["hour"]])
        return self.sigma_by_slot.reindex(idx).to_numpy()


def ashrae_stats(actual: np.ndarray, predicted: np.ndarray, n_params: int = 1) -> dict:
    """CV(RMSE) and NMBE as defined in ASHRAE Guideline 14."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    n, mean = len(actual), actual.mean()
    rmse = np.sqrt(((actual - predicted) ** 2).sum() / (n - n_params))
    nmbe = (actual - predicted).sum() / ((n - n_params) * mean)
    return {"n": int(n), "cv_rmse": round(float(rmse / mean), 4), "nmbe": round(float(nmbe), 4)}


def baseline_report(df: pd.DataFrame, base: Baseline) -> dict:
    full = df.copy()
    full["level"] = activity_level(full)
    test = full[full["ts"] >= C.TRAIN_END].copy()
    test["pred"] = base.predict(test)
    hourly = test.set_index("ts")[["kwh", "pred"]].resample("h").sum()
    daily = test.set_index("ts")[["kwh", "pred"]].resample("D").sum()
    monthly = test.set_index("ts")[["kwh", "pred"]].resample("MS").sum()
    h, d, m = (ashrae_stats(x["kwh"], x["pred"]) for x in (hourly, daily, monthly))
    return {
        "train_period": "2018-01-01 to 2018-06-30",
        "model": "shape(15-min slot, weekday) x trailing 7-day activity level",
        "test_period": "2018-07-01 to 2018-12-31 (unseen)",
        "hourly": {**h, "limit_cv": 0.30, "limit_nmbe": 0.10,
                   "pass": h["cv_rmse"] <= 0.30 and abs(h["nmbe"]) <= 0.10},
        "daily": d,
        "monthly": {**m, "limit_cv": 0.15, "limit_nmbe": 0.05,
                    "pass": m["cv_rmse"] <= 0.15 and abs(m["nmbe"]) <= 0.05},
        "daily_series": [{"date": str(i.date()), "actual": round(r.kwh, 0), "baseline": round(r.pred, 0)}
                         for i, r in daily.iterrows()],
    }


# ----------------------------------------------------------------------------
# 3. Health watch (predictive maintenance on electrical signatures)
# ----------------------------------------------------------------------------

def detect_events(df: pd.DataFrame, base: Baseline, z_drift: float = 2.5,
                  idle_floor_kw: float | None = None) -> pd.DataFrame:
    """Return one row per alert. Three detectors, each tied to a real failure mode.

    drift  sustained excess over baseline in working hours (lining/coil wear,
           worn bearings, dull tools, compressor leaks)
    idle   load left running at night (22:00-06:00) above the plant's own floor
    pf     power factor collapse (failed capacitor bank / APFC fault)
    """
    d = df.copy()
    d["pred"] = base.predict(d)
    d["sig"] = base.sigma(d)
    d["resid"] = d["kwh"] - d["pred"]
    d["z"] = d["resid"] / d["sig"]
    # 8-hour rolling mean of z; a sustained shift, not a single spike
    d["z8"] = d["z"].rolling(32, min_periods=24).mean()
    busy = d["pred"] > 15
    d["drift_flag"] = busy & (d["z8"] > z_drift / np.sqrt(8))

    night = (d["hour"] >= 22) | (d["hour"] < 6)
    if idle_floor_kw is None:
        idle_floor_kw = base.night_floor_kw
    # 3-hour rolling mean well above the plant's own night-time floor
    d["kw3"] = d["kw"].rolling(12, min_periods=10).mean()
    all_night = night.astype(int).rolling(12, min_periods=12).sum() == 12   # whole 3 h window is night
    d["idle_flag"] = all_night & (d["kw3"] > idle_floor_kw + 40) & (d["kw3"] - d["pred"] * 4 > 40)

    busy_pf = d["kw"] > 80
    d["pf2"] = d["pf"].where(busy_pf).rolling(8, min_periods=6).mean()
    pf_ref = base.pf_ref
    d["pf_flag"] = busy_pf & (d["pf2"] < pf_ref - 0.18)

    events = []
    for kind in ("drift", "idle", "pf"):
        flag = d[f"{kind}_flag"].fillna(False).to_numpy()
        starts = np.flatnonzero(flag & ~np.r_[False, flag[:-1]])
        for s in starts:
            e = s
            while e + 1 < len(flag) and flag[e + 1]:
                e += 1
            seg = d.iloc[s:e + 1]
            excess = float(seg["resid"].clip(lower=0).sum())
            events.append({
                "kind": kind,
                "start": seg["ts"].iloc[0],
                "end": seg["ts"].iloc[-1] + pd.Timedelta(minutes=C.INTERVAL_MIN),
                "intervals": int(len(seg)),
                "excess_kwh": round(excess, 1),
                "inr_at_risk": round(excess * float(seg["rate"].mean()), 0),
                "min_pf": round(float(seg["pf"].min()), 2),
            })
    ev = pd.DataFrame(events)
    if ev.empty:
        return ev
    # merge alerts of the same kind that are less than 4 hours apart
    ev = ev.sort_values(["kind", "start"]).reset_index(drop=True)
    merged = []
    for kind, grp in ev.groupby("kind"):
        cur = None
        for _, r in grp.iterrows():
            if cur is not None and r["start"] - cur["end"] < pd.Timedelta(hours=4):
                cur["end"] = max(cur["end"], r["end"])
                cur["intervals"] += r["intervals"]
                cur["excess_kwh"] += r["excess_kwh"]
                cur["inr_at_risk"] += r["inr_at_risk"]
                cur["min_pf"] = min(cur["min_pf"], r["min_pf"])
            else:
                if cur is not None:
                    merged.append(cur)
                cur = r.to_dict()
        merged.append(cur)
    return pd.DataFrame(merged).sort_values("start").reset_index(drop=True)


def inject_faults(test: pd.DataFrame, rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, list[dict]]:
    """Plant known faults into clean meter data so detection can be scored."""
    d = test.copy().reset_index(drop=True)
    truth = []
    days = sorted(d["date"].unique())
    used_days = set()

    def pick_day(weekday_only: bool):
        while True:
            day = days[rng.integers(3, len(days) - 3)]
            if day in used_days:
                continue
            if weekday_only and pd.Timestamp(day).dayofweek >= 5:
                continue
            used_days.add(day)
            return day

    for _ in range(n):   # drift: +12-20% on working hours for 2 days
        day = pick_day(True)
        lift = rng.uniform(0.12, 0.20)
        m = (d["ts"] >= pd.Timestamp(day)) & (d["ts"] < pd.Timestamp(day) + pd.Timedelta(days=2)) & (d["kwh"] > 20)
        d.loc[m, "kwh"] *= 1 + lift
        truth.append({"kind": "drift", "start": pd.Timestamp(day), "end": pd.Timestamp(day) + pd.Timedelta(days=2),
                      "size": f"+{lift:.0%} kWh"})
    for _ in range(n):   # idle: 60-120 kW left on 22:00-06:00
        day = pick_day(False)
        kw = rng.uniform(60, 120)
        s = pd.Timestamp(day) + pd.Timedelta(hours=22)
        m = (d["ts"] >= s) & (d["ts"] < s + pd.Timedelta(hours=8))
        d.loc[m, "kwh"] += kw * C.INTERVAL_MIN / 60
        truth.append({"kind": "idle", "start": s, "end": s + pd.Timedelta(hours=8), "size": f"{kw:.0f} kW left on"})
    for _ in range(n):   # pf: capacitor bank trips for one working day
        day = pick_day(True)
        m = (d["ts"] >= pd.Timestamp(day) + pd.Timedelta(hours=8)) & \
            (d["ts"] < pd.Timestamp(day) + pd.Timedelta(hours=20))
        d.loc[m, "kvarh_lag"] = d.loc[m, "kvarh_lag"] + d.loc[m, "kwh"] * 0.9
        truth.append({"kind": "pf", "start": pd.Timestamp(day) + pd.Timedelta(hours=8),
                      "end": pd.Timestamp(day) + pd.Timedelta(hours=20), "size": "capacitor bank off"})
    d = add_derived(d[["ts", "kwh", "kvarh_lag", "kvarh_lead"]])
    return d, truth


def score_detection(events: pd.DataFrame, truth: list[dict], weeks: float) -> dict:
    out, all_hit = {}, set()
    for kind in ("drift", "idle", "pf"):
        t = [x for x in truth if x["kind"] == kind]
        e = events[events["kind"] == kind] if not events.empty else events
        hits, delays = 0, []
        for x in t:
            ok = e[(e["start"] < x["end"] + pd.Timedelta(hours=2)) & (e["end"] > x["start"])]
            if len(ok):
                hits += 1
                all_hit.update(ok.index.tolist())
                delays.append(max(0.0, (ok["start"].min() - x["start"]).total_seconds() / 3600))
        out[kind] = {"planted": len(t), "caught": hits, "recall": round(hits / len(t), 3) if t else None,
                     "median_hours_to_alert": round(float(np.median(delays)), 1) if delays else None}
    false_alerts = 0 if events.empty else int(len(set(events.index) - all_hit))
    planted = sum(v["planted"] for v in out.values())
    caught = sum(v["caught"] for v in out.values())
    matched_alerts = int(len(all_hit))
    # event-level: each planted fault counts once (TP = caught); duplicate alerts on the same fault are
    # neither TP nor FP; alerts touching no planted fault are FP
    duplicates = matched_alerts - caught if matched_alerts > caught else 0
    precision = caught / (caught + false_alerts) if (caught + false_alerts) else None
    recall = caught / planted
    out["overall"] = {"planted": planted, "caught": caught, "missed": planted - caught, "recall": round(recall, 3),
                      "alerts": int(len(events)), "matched_alerts": matched_alerts, "unmatched_alerts": false_alerts,
                      "duplicate_alerts": int(duplicates),
                      "precision": round(precision, 3) if precision is not None else None,
                      "precision_dup_false": round(caught / (caught + false_alerts + duplicates), 3) if (caught + false_alerts) else None,
                      "f1": round(2 * precision * recall / (precision + recall), 3) if precision else None,
                      "false_alerts_per_week": round(false_alerts / weeks, 2)}
    return out


# ----------------------------------------------------------------------------
# 4. Tariff: ToD cost and constrained load shifting
# ----------------------------------------------------------------------------

def optimise_shift(df: pd.DataFrame, flexible_share: float = C.FLEXIBLE_SHARE_OF_PEAK,
                   cap_kva: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Move a flexible slice of peak-window energy into the same day's solar window.

    Greedy fill: lowest-load solar intervals first, never pushing any interval
    above the demand cap, so the optimiser can never trigger a demand penalty.
    """
    cap_kva = cap_kva or C.CONTRACT_KVA * C.DEMAND_GUARD_SHARE
    cap_kwh = cap_kva * C.INTERVAL_MIN / 60 * 0.95      # leave room for reactive load
    d = df.copy()
    d["kwh_new"] = d["kwh"]
    moved_total = 0.0
    for day, idx in d.groupby("date").groups.items():
        day_rows = d.loc[idx]
        peak_rows = day_rows[day_rows["window"] == "peak"]
        solar_rows = day_rows[day_rows["window"] == "solar"]
        if peak_rows.empty or solar_rows.empty:
            continue
        to_move = peak_rows["kwh"].sum() * flexible_share
        q = (solar_rows["kvarh_lag"] - solar_rows["kvarh_lead"]).clip(lower=0)
        kva_cap_kwh = cap_kva * C.INTERVAL_MIN / 60
        p_max = np.sqrt((kva_cap_kwh ** 2 - q ** 2).clip(lower=0))        # max kWh keeping kVA under the cap
        headroom = (np.minimum(p_max, cap_kwh) - solar_rows["kwh"]).clip(lower=0).sort_values(ascending=False)
        placed = 0.0
        for i, room in headroom.items():
            take = min(room * 0.5, to_move - placed)       # spread, don't fill to the cap
            if take <= 0:
                break
            d.at[i, "kwh_new"] += take
            placed += take
        if placed > 0:
            scale = placed / peak_rows["kwh"].sum()
            d.loc[peak_rows.index, "kwh_new"] = peak_rows["kwh"] * (1 - scale)
            moved_total += placed
    before = (d["kwh"] * d["rate"]).sum()
    after = (d["kwh_new"] * d["rate"]).sum()
    hours = C.INTERVAL_MIN / 60
    # reactive energy stays with its interval; recompute apparent power after the shift
    kvarh = (d["kvarh_lag"] - d["kvarh_lead"]).clip(lower=0)
    d["kva_new"] = np.sqrt(d["kwh_new"] ** 2 + kvarh ** 2) / hours
    warn = C.CONTRACT_KVA * C.DEMAND_GUARD_SHARE
    return d, {
        "flexible_share_assumed": flexible_share,
        "kwh_moved": round(moved_total, 0),
        "share_of_total_kwh": round(moved_total / d["kwh"].sum(), 4),
        "cost_before_inr": round(before, 0),
        "cost_after_inr": round(after, 0),
        "saving_inr": round(before - after, 0),
        "saving_pct": round((before - after) / before, 5),
        "kwh_unchanged": bool(abs(d["kwh_new"].sum() - d["kwh"].sum()) < 1e-6 * d["kwh"].sum() + 1e-3),
        "max_kw_before": round(d["kwh"].max() / hours, 1),
        "max_kw_after": round(d["kwh_new"].max() / hours, 1),
        "max_kva_before": round(float(d["kva"].max()), 1),
        "max_kva_after": round(float(d["kva_new"].max()), 1),
        "intervals_over_warn_before": int((d["kva"] > warn).sum()),
        "intervals_over_warn_after": int((d["kva_new"] > warn).sum()),
        "intervals_over_contract_before": int((d["kva"] > C.CONTRACT_KVA).sum()),
        "intervals_over_contract_after": int((d["kva_new"] > C.CONTRACT_KVA).sum()),
        "warn_kva": round(warn, 0),
        "cap_kva": round(cap_kva, 0),
    }


def demand_guard(df: pd.DataFrame) -> dict:
    limit = C.CONTRACT_KVA * C.DEMAND_GUARD_SHARE
    hits = df[df["kva"] > limit]
    return {"contract_kva": C.CONTRACT_KVA, "warn_at_kva": round(limit, 0),
            "intervals_over_warn": int(len(hits)), "days_with_warning": int(hits["date"].nunique()),
            "max_kva": round(df["kva"].max(), 0)}


def power_factor_report(df: pd.DataFrame) -> dict:
    busy = df[df["kw"] > 80]
    low = busy[busy["pf"] < 0.90]
    # reactive energy a correctly sized APFC panel would supply in busy hours
    hours = C.INTERVAL_MIN / 60
    q_needed = (busy["kw"] * (np.tan(np.arccos(busy["pf"].clip(0.3, 1))) -
                              np.tan(np.arccos(C.PF_TARGET)))).clip(lower=0)
    return {"busy_intervals": int(len(busy)), "busy_pf_median": round(float(busy["pf"].median()), 3),
            "busy_share_below_0_90": round(len(low) / max(len(busy), 1), 3),
            "apfc_kvar_p95": round(float(q_needed.quantile(0.95)), 0),
            "kvarh_to_compensate": round(float((q_needed * hours).sum()), 0)}


# ----------------------------------------------------------------------------
# 5. Simulated pilot + M&V proof pack
# ----------------------------------------------------------------------------

def simulate_pilot(df: pd.DataFrame, base: Baseline, idle_cut: float = C.IDLE_CUT_SHARE,
                   shift: bool = True) -> pd.DataFrame:
    """What the test half-year looks like if the coach's actions are taken.

    Actions: (a) quiet-hour load above the plant's own floor is trimmed by idle_cut,
    (b) the flexible slice of peak load moves to solar hours.
    """
    d = df.copy()
    quiet = base.predict(d) < 10
    floor = d.loc[quiet, "kwh"].quantile(0.25)
    excess = (d["kwh"] - floor).clip(lower=0)
    d.loc[quiet, "kwh"] = d.loc[quiet, "kwh"] - excess[quiet] * idle_cut
    if shift:
        shifted, _ = optimise_shift(d)
        d["kwh"] = shifted["kwh_new"]
    return add_derived(d[["ts", "kwh", "kvarh_lag", "kvarh_lead"]])


def proof_pack(post: pd.DataFrame, base: Baseline, activity_source: pd.DataFrame) -> list[dict]:
    """Monthly IPMVP Option C style statement: adjusted baseline vs metered energy.

    The adjusted baseline needs the plant's activity level for each day. In a pilot
    plant that comes from the melt log (tonnes). In this demo it comes from the
    original, untouched meter data, so savings are not absorbed into the baseline.
    """
    src = activity_source.copy()
    src["level"] = activity_level(src)
    lvl = src.set_index("ts")["level"]
    a = post.copy()
    a["pred"] = base.predict(a, level=lvl.reindex(a["ts"]).to_numpy())
    a["pred_inr"] = a["pred"] * a["rate"]
    g = a.groupby("month").agg(baseline_kwh=("pred", "sum"), metered_kwh=("kwh", "sum"),
                               baseline_inr=("pred_inr", "sum"), metered_inr=("inr", "sum"))
    rows = []
    for m, r in g.iterrows():
        saved = r.baseline_kwh - r.metered_kwh
        rows.append({"month": m, "baseline_kwh": round(float(r.baseline_kwh), 0),
                     "metered_kwh": round(float(r.metered_kwh), 0),
                     "saved_kwh": round(float(saved), 0), "saved_pct": round(float(saved / r.baseline_kwh), 4),
                     "saved_inr": round(float(r.baseline_inr - r.metered_inr), 0),
                     "avoided_tco2": round(float(saved * C.GRID_EF_T_PER_MWH / 1000), 2)})
    return rows
