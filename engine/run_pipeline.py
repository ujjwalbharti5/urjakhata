"""Run every UrjaKhata engine on the dataset and write:

  web/data/urjakhata.json   everything the dashboard shows
  results/results.json      measured results (machine-readable)
  results/RESULTS.md        measured results (for judges)

Usage:  python -m engine.run_pipeline
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from . import core as K

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [7, 11, 23, 31, 47, 59, 71, 83, 97, 101]


def _clean(o):
    """Make numpy / pandas values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.strftime("%Y-%m-%d %H:%M")
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def weekly_series(daily: list[dict]) -> list[dict]:
    d = pd.DataFrame(daily)
    d["date"] = pd.to_datetime(d["date"])
    g = d.set_index("date")[["actual", "baseline"]].resample("W-SUN")
    w, n = g.sum(), g.size()
    w = w[n == 7]                      # full Monday-Sunday weeks only
    return [{"week": "w/e " + i.strftime("%d %b"), "actual": round(r.actual, 0), "baseline": round(r.baseline, 0)}
            for i, r in w.iterrows()]


def verify_alerts(events: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """For each alert, check the same clock hours on the next 3 days.

    No one acted on these 2018 alerts, so this shows whether the pattern persisted
    on its own. In a pilot the same check runs after the supervisor marks the action done.
    """
    if events.empty:
        return events
    s = df.set_index("ts")
    rows = []
    for _, e in events.iterrows():
        during = s.loc[e["start"]:e["end"] - pd.Timedelta(minutes=1)]
        after = pd.concat([s.loc[e["start"] + pd.Timedelta(days=k):e["end"] + pd.Timedelta(days=k) - pd.Timedelta(minutes=1)]
                           for k in (1, 2, 3)])
        if e["kind"] == "pf":
            b, a = float(during["pf"].min()), float(after.loc[after["kw"] > 80, "pf"].min()) if (after["kw"] > 80).any() else np.nan
            cleared = bool(np.isnan(a) or a > b + 0.10)
            metric = "min power factor"
        else:
            b, a = float(during["kw"].mean()), float(after["kw"].mean()) if len(after) else np.nan
            cleared = bool(np.isnan(a) or a < b * 0.8)
            metric = "average kW"
        rows.append({**e.to_dict(), "check_metric": metric, "during": round(b, 2), "next3days": round(a, 2) if not np.isnan(a) else None,
                     "pattern_after": "cleared" if cleared else "recurred"})
    return pd.DataFrame(rows)


def coach_message(ev: dict) -> dict:
    """Turn an alert into one rupee-valued instruction, in English and Hindi."""
    hrs = max(ev["intervals"] * C.INTERVAL_MIN / 60, 0.25)
    if ev["kind"] == "idle":
        return {"who": "Shift supervisor", "title": "Load left running at night",
                "en": f"Night load has stayed high for {hrs:.1f} h. Switch off compressors, fans and lights "
                      f"that are not needed.",
                "hi": "रात में लोड चालू है। जो कंप्रेसर, पंखे और लाइट ज़रूरी नहीं, उन्हें बंद करें।",
                "action": "Switch off"}
    if ev["kind"] == "pf":
        return {"who": "Maintenance", "title": "Power factor collapsed",
                "en": f"Power factor fell to {ev['min_pf']:.2f}. Check the capacitor bank / APFC panel today.",
                "hi": f"पावर फ़ैक्टर {ev['min_pf']:.2f} पर गिर गया है। आज ही कैपेसिटर बैंक / APFC पैनल जाँचें।",
                "action": "Inspect APFC"}
    return {"who": "Maintenance", "title": "Drawing more than normal",
            "en": f"The plant drew {ev['excess_kwh']:.0f} kWh above its normal pattern over {hrs:.1f} h. "
                  f"Check furnace lining, motor bearings and air leaks at the next stop.",
            "hi": f"प्लांट ने सामान्य से {ev['excess_kwh']:.0f} kWh ज़्यादा बिजली ली है। अगले स्टॉप पर फ़र्नेस "
                  f"लाइनिंग, मोटर बेयरिंग और एयर लीक जाँचें।",
            "action": "Schedule check"}


def main():
    df = K.load_readings(os.path.join(ROOT, C.DATA_FILE))
    train = df[df["ts"] < C.TRAIN_END].reset_index(drop=True)
    test = df[df["ts"] >= C.TRAIN_END].reset_index(drop=True)
    base = K.Baseline().fit(train)
    weeks = (test["ts"].max() - test["ts"].min()).days / 7

    # 1. Ledger -------------------------------------------------------------
    ledger = K.ledger_summary(df)
    monthly = K.monthly_ledger(df)
    daily = df.groupby("date").agg(kwh=("kwh", "sum"), inr=("inr", "sum"), kgco2=("kgco2", "sum"),
                                   peak_kva=("kva", "max")).reset_index()
    hourly_profile = (df.groupby(["weekend", "hour"])["kw"].mean().unstack(0)
                      .rename(columns={0: "weekday", 1: "weekend"}).round(1))

    # 2. Baseline accuracy ----------------------------------------------------
    bl = K.baseline_report(df, base)

    # 3. Health watch: real data, then fault-injection test --------------------
    def detect(test_frame):
        full = pd.concat([train, test_frame]).reset_index(drop=True)
        ev = K.detect_events(full, base)
        return ev[ev["start"] >= pd.Timestamp(C.TRAIN_END)].reset_index(drop=True)

    real_events = detect(test)
    real_events = verify_alerts(real_events, df)
    runs = []
    for seed in SEEDS:
        inj, truth = K.inject_faults(test, np.random.default_rng(seed), C.N_FAULTS_PER_TYPE)
        runs.append(K.score_detection(detect(inj), truth, weeks))

    def agg(kind, key):
        vals = [r[kind][key] for r in runs if r[kind][key] is not None]
        return {"mean": round(float(np.mean(vals)), 3), "min": round(float(np.min(vals)), 3),
                "max": round(float(np.max(vals)), 3)}

    detection = {
        "method": f"{len(SEEDS)} runs; each plants {C.N_FAULTS_PER_TYPE} faults of each type "
                  f"({3 * C.N_FAULTS_PER_TYPE} total) into the real Jul-Dec 2018 data, then scores alerts",
        "by_type": {k: {"recall": agg(k, "recall"), "median_hours_to_alert": agg(k, "median_hours_to_alert")}
                    for k in ("drift", "idle", "pf")},
        "overall_recall": agg("overall", "recall"),
        "precision": agg("overall", "precision"),
        "precision_dup_false": agg("overall", "precision_dup_false"),
        "f1": agg("overall", "f1"),
        "counts_per_run": {k: round(float(np.mean([r["overall"][k] for r in runs])), 1)
                           for k in ("planted", "caught", "missed", "alerts", "matched_alerts", "unmatched_alerts", "duplicate_alerts")},
        "definitions": {
            "caught": "a planted fault counts as caught when an alert of the same type overlaps its window "
                      "(alert starts before the fault ends + 2 h and ends after the fault starts)",
            "recall": "planted faults caught / planted faults",
            "precision": "event level, one alert per fault: caught faults / (caught faults + alerts touching no planted fault). "
                         "Extra alerts on an already-caught fault are counted separately as duplicates. Every alert that touches "
                         "no planted fault counts as false, even if real plant behaviour caused it",
            "runs": "each run plants faults on different, randomly chosen days of Jul-Dec 2018 (fixed seeds)",
        },
        "unmatched_alerts_per_week": agg("overall", "false_alerts_per_week"),
        "alerts_on_untouched_data": {"total": int(len(real_events)),
                                     "per_week": round(len(real_events) / weeks, 2),
                                     "by_type": real_events.groupby("kind").size().to_dict() if len(real_events) else {}},
    }

    # demo day for the live replay: one planted idle + pf fault on real data
    inj, truth = K.inject_faults(test, np.random.default_rng(SEEDS[0]), C.N_FAULTS_PER_TYPE)
    demo_events = detect(inj)
    pf_truth = [t for t in truth if t["kind"] == "pf"][0]
    demo_day = pf_truth["start"].normalize()
    day = inj[(inj["ts"] >= demo_day) & (inj["ts"] < demo_day + pd.Timedelta(days=1))].copy()
    full_inj = pd.concat([train, inj]).reset_index(drop=True)
    full_inj["level"] = K.activity_level(full_inj)
    day["pred"] = base.predict(full_inj.set_index("ts").loc[day["ts"]].reset_index())
    day_events = demo_events[(demo_events["start"] < demo_day + pd.Timedelta(days=1)) &
                             (demo_events["end"] > demo_day)]

    # 4. Tariff --------------------------------------------------------------
    shifted, shift = K.optimise_shift(df)
    shift_sens = []
    for share in (0.10, 0.20, 0.30):
        _, s = K.optimise_shift(df, flexible_share=share)
        shift_sens.append({"flexible_share": share, "saving_inr": s["saving_inr"], "saving_pct": s["saving_pct"],
                           "kwh_moved": s["kwh_moved"], "max_kva_after": s["max_kva_after"],
                           "intervals_over_warn_after": s["intervals_over_warn_after"],
                           "intervals_over_contract_after": s["intervals_over_contract_after"]})
    guard = K.demand_guard(df)
    pf = K.power_factor_report(df)
    window_profile = []
    for w in ("night", "solar", "peak"):
        window_profile.append({"window": w,
                               "kwh_before": round(float(shifted.loc[shifted["window"] == w, "kwh"].sum()), 0),
                               "kwh_after": round(float(shifted.loc[shifted["window"] == w, "kwh_new"].sum()), 0)})

    # 5. Simulated pilot + proof pack ----------------------------------------
    pilot = K.simulate_pilot(df, base)
    attribution = []
    for label, kw in (("Night idle trim only", dict(shift=False)),
                      ("ToD shift only", dict(idle_cut=0.0)),
                      ("Both actions", {})):
        sim = K.simulate_pilot(df, base, **kw)
        a, b = test, sim[sim["ts"] >= C.TRAIN_END]
        attribution.append({"action": label,
                            "kwh_saved": abs(round(float(a["kwh"].sum() - b["kwh"].sum()), 0)) if abs(a["kwh"].sum() - b["kwh"].sum()) < 0.5 else round(float(a["kwh"].sum() - b["kwh"].sum()), 0),
                            "kwh_pct": round(float(1 - b["kwh"].sum() / a["kwh"].sum()), 4) + 0.0,
                            "inr_saved": round(float(a["inr"].sum() - b["inr"].sum()), 0),
                            "inr_pct": round(float(1 - b["inr"].sum() / a["inr"].sum()), 4),
                            "tco2_avoided": round(float((a["kwh"].sum() - b["kwh"].sum()) * C.GRID_EF_T_PER_MWH / 1000), 2) + 0.0})
    pilot_test = pilot[pilot["ts"] >= C.TRAIN_END]
    scenario = []
    for m in sorted(test["month"].unique()):
        a = test[test["month"] == m]
        b = pilot_test[pilot_test["month"] == m]
        scenario.append({"month": m, "before_kwh": round(float(a["kwh"].sum()), 0),
                         "after_kwh": round(float(b["kwh"].sum()), 0),
                         "before_inr": round(float(a["inr"].sum()), 0),
                         "after_inr": round(float(b["inr"].sum()), 0),
                         "saved_inr": round(float(a["inr"].sum() - b["inr"].sum()), 0),
                         "saved_kwh": round(float(a["kwh"].sum() - b["kwh"].sum()), 0),
                         "avoided_tco2": round(float((a["kwh"].sum() - b["kwh"].sum()) * C.GRID_EF_T_PER_MWH / 1000), 2)})
    model_pack = K.proof_pack(test, base, df)
    period_bias = (sum(r["metered_kwh"] for r in model_pack) - sum(r["baseline_kwh"] for r in model_pack)) / \
        sum(r["baseline_kwh"] for r in model_pack)

    # coach feed: highest-value alerts on the untouched data
    feed = []
    if len(real_events):
        top = real_events.sort_values("inr_at_risk", ascending=False).head(12).sort_values("start")
        for _, r in top.iterrows():
            ev = r.to_dict()
            feed.append({**ev, **coach_message(ev)})

    results = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": {"name": "Steel Industry Energy Consumption (UCI ML Repository, id 851)",
                    "type": "real plant meter data, 15-minute intervals",
                    "rows": int(len(df)), "rows_in_file": 35040, "from": "2018-01-01", "to": "2018-12-31",
                    "cleaning": "each day's final reading is stamped 00:00 on the same date in the file; it is moved to "
                                "midnight of the next day so all 35,040 readings fall in order in 2018",
                    "note": "Real readings from a steel plant (DAEWOO Steel, South Korea, 2018). Re-priced with "
                            "an Indian ToD tariff and the CEA grid factor; faults in the detection test are planted."},
        "assumptions": {"base_rate_inr_per_kwh": C.BASE_RATE_INR_PER_KWH,
                        "tod_windows": C.TOD_WINDOWS, "grid_ef_t_per_mwh": C.GRID_EF_T_PER_MWH,
                        "contract_kva": C.CONTRACT_KVA, "flexible_share_of_peak": C.FLEXIBLE_SHARE_OF_PEAK,
                        "idle_cut_share": C.IDLE_CUT_SHARE},
        "ledger": ledger,
        "baseline": {k: v for k, v in bl.items() if k != "daily_series"},
        "baseline_period_bias": round(period_bias, 4),
        "detection": detection,
        "tariff_shift": shift,
        "tariff_shift_sensitivity": shift_sens,
        "demand_guard": guard,
        "power_factor": pf,
        "pilot_attribution": attribution,
        "alert_followup": {"alerts": int(len(real_events)),
                           "cleared_next_3_days": int((real_events["pattern_after"] == "cleared").sum()) if len(real_events) else 0,
                           "recurred_next_3_days": int((real_events["pattern_after"] == "recurred").sum()) if len(real_events) else 0,
                           "note": "same clock hours on the next 3 days of real data; nobody acted in 2018, so this measures persistence, not savings"},
        "pilot_scenario_total": {
            "saved_inr": round(sum(r["saved_inr"] for r in scenario), 0),
            "saved_pct_inr": round(sum(r["saved_inr"] for r in scenario) / sum(r["before_inr"] for r in scenario), 4),
            "saved_kwh": round(sum(r["saved_kwh"] for r in scenario), 0),
            "saved_pct_kwh": round(sum(r["saved_kwh"] for r in scenario) / sum(r["before_kwh"] for r in scenario), 4),
            "avoided_tco2": attribution[-1]["tco2_avoided"],
        },
    }

    web = {
        "meta": {"plant": "Demo plant (real 2018 steel-plant meter data)", "generated": results["generated"],
                 "dataset": results["dataset"], "assumptions": results["assumptions"]},
        "results": results,
        "monthly": monthly,
        "daily": [{"date": str(r.date), "kwh": round(r.kwh, 0), "inr": round(r.inr, 0),
                   "tco2": round(r.kgco2 / 1000, 3), "peak_kva": round(r.peak_kva, 0)} for r in daily.itertuples()],
        "hourly_profile": {"hours": list(range(24)),
                           "weekday": hourly_profile["weekday"].tolist(),
                           "weekend": hourly_profile["weekend"].tolist()},
        "baseline_weekly": weekly_series(bl["daily_series"]),
        "tod_windows": [{"name": n, "start": s, "end": e, "rate": round(C.BASE_RATE_INR_PER_KWH * m, 2)}
                        for n, s, e, m in C.TOD_WINDOWS],
        "window_profile": window_profile,
        "replay": {"date": str(demo_day.date()),
                   "note": "Real readings for this day with a planted capacitor-bank failure (power factor test).",
                   "points": [{"t": r.ts.strftime("%H:%M"), "kw": round(r.kw, 1), "kva": round(r.kva, 1),
                               "pred_kw": round(r.pred * 4, 1), "pf": round(r.pf, 3), "rate": r.rate,
                               "window": r.window} for r in day.itertuples()],
                   "events": [{**e, **coach_message(e)} for e in day_events.to_dict("records")]},
        "alerts": [{**e, **coach_message(e)} for e in real_events.sort_values("start").to_dict("records")],
        "coach_feed": feed,
        "proof_scenario": scenario,
        "proof_model": model_pack,
    }

    os.makedirs(os.path.join(ROOT, "web", "data"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "web", "data", "urjakhata.json"), "w") as f:
        json.dump(_clean(web), f, separators=(",", ":"))
    with open(os.path.join(ROOT, "web", "data", "urjakhata.js"), "w") as f:
        f.write("window.URJA = " + json.dumps(_clean(web), separators=(",", ":")) + ";\n")
    with open(os.path.join(ROOT, "results", "results.json"), "w") as f:
        json.dump(_clean(results), f, indent=2)
    write_markdown(_clean(results))
    print("done:", results["generated"])


def write_markdown(r: dict):
    d, t, b, g, p = r["detection"], r["tariff_shift"], r["baseline"], r["demand_guard"], r["power_factor"]
    L = r["ledger"]
    lines = [
        "# UrjaKhata prototype: measured results",
        "",
        f"Generated {r['generated']} by `python -m engine.run_pipeline`. All numbers below are produced by the code in this repo.",
        "",
        "## Data",
        f"- {r['dataset']['name']}: {r['dataset']['type']}, {r['dataset']['rows']:,} rows, "
        f"{r['dataset']['from']} to {r['dataset']['to']}.",
        f"- {r['dataset']['note']}",
        f"- Assumptions: base energy rate ₹{r['assumptions']['base_rate_inr_per_kwh']}/kWh; ToD solar 09-17 at 0.8x, "
        f"peak 17-24 at 1.2x; CEA grid factor {r['assumptions']['grid_ef_t_per_mwh']} tCO2/MWh; contract demand "
        f"{r['assumptions']['contract_kva']} kVA.",
        "",
        "## 1. Energy ledger (full year, real data)",
        f"- {L['mwh']:,} MWh, ₹{L['inr'] / 1e5:.1f} lakh on the ToD tariff, {L['tco2']:,} tCO2.",
        f"- {L['by_window']['peak']['share_kwh']:.0%} of energy falls in the peak window; energy-weighted power factor {L['pf_energy_weighted']}.",
        "",
        "## 2. Health watch: fault-detection test",
        f"- Method: {d['method']}.",
        f"- Faults caught: **{d['overall_recall']['mean']:.0%}** on average (range {d['overall_recall']['min']:.0%}-{d['overall_recall']['max']:.0%}).",
    ]
    names = {"drift": "Sustained over-consumption (+12-20% for 2 days)", "idle": "Load left on at night (60-120 kW)",
             "pf": "Capacitor bank failure (power factor collapse)"}
    for k, v in d["by_type"].items():
        lines.append(f"  - {names[k]}: {int(v['recall']['mean'] * 100 + 0.5 + 1e-9)}% caught, median {v['median_hours_to_alert']['mean']:.1f} h to alert.")
    c = d["counts_per_run"]
    af = r["alert_followup"]
    lines += [
        f"- Average per run: {c['planted']:.0f} planted, {c['caught']:.1f} caught (TP), {c['missed']:.1f} missed (FN); "
        f"{c['alerts']:.1f} alerts raised, {c['matched_alerts']:.1f} matched a planted fault, {c['unmatched_alerts']:.1f} did not.",
        f"- Recall {d['overall_recall']['mean']:.0%}, precision {d['precision']['mean']:.1%}, F1 {d['f1']['mean']:.2f}. "
        "Alerts not matched to a planted fault come from real behaviour in the data and cannot be confirmed without plant logs, "
        f"so every one of them counts as false. If duplicate alerts are counted as false too, precision is {d['precision_dup_false']['mean']:.1%}.",
        "- Definitions: " + "; ".join(f"*{k}*: {v}" for k, v in d["definitions"].items()) + ".",
        f"- Follow-up on the {af['alerts']} alerts raised on untouched Jul-Dec data: the pattern cleared within 3 days for "
        f"{af['cleared_next_3_days']} and recurred for {af['recurred_next_3_days']} ({af['note']}).",
        "",
        "## 3. Tariff optimiser (ToD)",
        f"- Moving {t['flexible_share_assumed']:.0%} of peak-window energy into the same day's solar hours cuts the bill by "
        f"**{t['saving_pct']:.1%} (₹{t['saving_inr'] / 1e5:.2f} lakh a year)** with total kWh unchanged.",
        "- Shifted energy only goes into intervals with apparent-power (kVA) headroom below the warning level:",
        "",
        "| Apparent demand | Before shift | After shift |",
        "|---|---|---|",
        f"| Highest 15-min demand (kVA) | {t['max_kva_before']:.0f} | {t['max_kva_after']:.0f} |",
        f"| Intervals above warning ({t['warn_kva']:.0f} kVA) | {t['intervals_over_warn_before']} | {t['intervals_over_warn_after']} |",
        f"| Intervals above contract ({r['assumptions']['contract_kva']} kVA) | {t['intervals_over_contract_before']} | {t['intervals_over_contract_after']} |",
        "",
        "- Sensitivity: " + "; ".join(f"{s['flexible_share']:.0%} flexible → {s['saving_pct']:.1%}"
                                      for s in r["tariff_shift_sensitivity"]) + ".",
        f"- Demand guard: {g['intervals_over_warn']} intervals on {g['days_with_warning']} days crossed "
        f"{g['warn_at_kva']:.0f} kVA (92% of contract); maximum {g['max_kva']:.0f} kVA. These come from low power factor, not from the shift.",
        f"- Power factor: {p['busy_share_below_0_90']:.0%} of working intervals below 0.90. Preliminary estimate: an APFC panel of about "
        f"{p['apfc_kvar_p95']:.0f} kVAR (95th percentile of the reactive gap) would hold 0.95; final sizing needs a site study.",
        "",
        "## 4. Baseline for measurement & verification (IPMVP-inspired, whole facility)",
        f"- Model: {b['model']}. Trained {b['train_period']}, tested {b['test_period']}.",
        f"- Monthly CV(RMSE) **{b['monthly']['cv_rmse']:.1%}**, NMBE {b['monthly']['nmbe']:.1%} → "
        f"{'within' if b['monthly']['pass'] else 'outside'} the ASHRAE Guideline 14 monthly limits (15% / ±5%).",
        f"- Hourly CV(RMSE) {b['hourly']['cv_rmse']:.0%} → misses the 30% hourly limit. The dataset has no production "
        f"(tonnage) record; the pilot adds the melt log for a production-adjusted baseline.",
        "- Exploratory, not a G14-compliant baseline (it trains on 6 months, not 12), and not a certified M&V statement.",
        "",
        "## 5. Simulated savings scenario (Jul-Dec 2018, real readings)",
        "",
        "| Action | kWh saved | % of kWh | ₹ saved | % of bill | tCO2 avoided |",
        "|---|---|---|---|---|---|",
    ] + [f"| {a['action']} | {a['kwh_saved']:,.0f} | {a['kwh_pct']:.1%} | {a['inr_saved']:,.0f} | {a['inr_pct']:.1%} | {a['tco2_avoided']:.2f} |"
         for a in r["pilot_attribution"]] + [
        "",
        f"- Assumptions: night idle above the plant's own floor trimmed {r['assumptions']['idle_cut_share']:.0%}; "
        f"{r['assumptions']['flexible_share_of_peak']:.0%} of peak-window energy moved to solar hours. Output unchanged.",
        "- The bill saving comes mostly from the ToD shift; the energy and carbon saving comes only from the night idle trim.",
        "- Simulation on real data; not field-verified.",
        "",
        "## Capability status",
        "",
        "| Capability | Status |",
        "|---|---|",
        "| Energy ledger (kWh, ₹ at ToD, kgCO2) on real 15-min data | Built, measured |",
        "| Baseline model + ASHRAE G14 accuracy checks | Built, measured |",
        "| Fault detection (night load, capacitor bank, drift) | Built, tested on planted faults |",
        "| ToD optimiser with kVA guard | Built, simulated |",
        "| Per-tonne ledger (daily output entry) | Built; tonnage in demo is illustrative |",
        "| Detect → acknowledge → done → verify workflow | Built in dashboard; supervisor replies simulated |",
        "| Evidence report (printable) | Built |",
        "| WhatsApp delivery, meter gateway, Schneider meter integration | Designed, not built |",
        "| Field savings verification | Planned (pilot) |",
    ]
    with open(os.path.join(ROOT, "results", "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
