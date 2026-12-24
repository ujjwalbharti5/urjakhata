"""Rooftop-solar screen: how much of a plant's own load could rooftop solar serve?

Load:  real 15-minute kWh of the test plant (UCI steel dataset, 2018).
Solar: ASSUMED clear-sky-shaped day, 06:30-18:30, same every day, scaled to
       1,460 kWh per kWp a year (about 4 kWh per kWp a day, a typical Indian figure).
It is a sizing screen, not a yield study: no weather, season, shading or roof check.
Only solar used on site is counted; export is reported but given no value.

Run from the repo root:  python experiments/solar_screen.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from engine import config as C
from engine.core import load_readings

YIELD = 1460.0
SIZES = (50, 100, 150, 200)

def solar_kwh_per_kwp(ts):
    h = ts.dt.hour + ts.dt.minute / 60 + 0.125
    s = np.where((h > 6.5) & (h < 18.5), np.sin(np.pi * (h - 6.5) / 12) ** 1.3, 0.0)
    return s * YIELD / s.sum()

def screen(df, sizes=SIZES):
    unit, load, out = solar_kwh_per_kwp(df["ts"]), df["kwh"].to_numpy(), []
    for k in sizes:
        gen = unit * k
        used = np.minimum(gen, load)
        out.append(dict(kwp=k, generated_mwh=gen.sum() / 1e3, used_mwh=used.sum() / 1e3,
                        used_on_site=used.sum() / gen.sum(), share_of_kwh=used.sum() / load.sum(),
                        tco2_avoided=used.sum() * C.GRID_EF_T_PER_MWH / 1e3,
                        bill_value_lakh=(used * df["rate"].to_numpy()).sum() / 1e5))
    return pd.DataFrame(out)

if __name__ == "__main__":
    df = load_readings()
    r = screen(df)
    print(r.round(3).to_string(index=False))
    r.round(4).to_csv(pathlib.Path(__file__).with_name("solar_screen_results.csv"), index=False)
