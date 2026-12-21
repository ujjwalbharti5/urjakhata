"""Checks that the engines behave as the results claim.  Run:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from engine import config as C
from engine import core as K


@pytest.fixture(scope="module")
def data():
    df = K.load_readings()
    train = df[df["ts"] < C.TRAIN_END].reset_index(drop=True)
    test = df[df["ts"] >= C.TRAIN_END].reset_index(drop=True)
    return df, train, test, K.Baseline().fit(train)


def test_ledger_adds_up(data):
    df, *_ = data
    assert len(df) == 35040
    assert df["ts"].is_unique and df["ts"].diff().dropna().dt.total_seconds().eq(900).all()
    assert df["kwh"].min() >= 0
    led = K.ledger_summary(df)
    windows = sum(v["kwh"] for v in led["by_window"].values())
    assert abs(windows - led["kwh"]) < 1
    assert abs(led["tco2"] - led["kwh"] * C.GRID_EF_T_PER_MWH / 1000) < 0.5


def test_tod_rates(data):
    df, *_ = data
    assert df.loc[df["hour"] == 10, "rate"].eq(C.BASE_RATE_INR_PER_KWH * 0.8).all()
    assert df.loc[df["hour"] == 19, "rate"].eq(C.BASE_RATE_INR_PER_KWH * 1.2).all()
    assert df.loc[df["hour"] == 3, "rate"].eq(C.BASE_RATE_INR_PER_KWH).all()


def test_shift_keeps_energy_and_demand_cap(data):
    df, *_ = data
    shifted, s = K.optimise_shift(df)
    assert s["kwh_unchanged"]
    assert s["saving_inr"] > 0
    # no new apparent-power (kVA) exceedances are created by the shift
    assert s["intervals_over_warn_after"] <= s["intervals_over_warn_before"]
    assert s["max_kva_after"] <= s["max_kva_before"] + 1e-6
    # the optimiser never creates a new demand peak
    assert shifted["kwh_new"].max() <= max(df["kwh"].max(), s["cap_kva"] * 0.25) + 1e-6


def test_baseline_meets_ashrae_monthly(data):
    df, _, _, base = data
    rep = K.baseline_report(df, base)
    assert rep["monthly"]["cv_rmse"] <= 0.15
    assert abs(rep["monthly"]["nmbe"]) <= 0.05


def test_detects_planted_faults(data):
    _, train, test, base = data
    inj, truth = K.inject_faults(test, np.random.default_rng(7), 10)
    full = pd.concat([train, inj]).reset_index(drop=True)
    ev = K.detect_events(full, base)
    ev = ev[ev["start"] >= pd.Timestamp(C.TRAIN_END)].reset_index(drop=True)
    score = K.score_detection(ev, truth, weeks=26)
    assert score["idle"]["recall"] >= 0.9
    assert score["pf"]["recall"] >= 0.9
    assert score["overall"]["recall"] >= 0.7


def test_ashrae_stats_perfect_fit():
    a = np.array([10.0, 12, 14, 16])
    s = K.ashrae_stats(a, a)
    assert s["cv_rmse"] == 0 and s["nmbe"] == 0
