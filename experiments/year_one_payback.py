"""Year-one payback at 49 German plants from the tariff shift alone (slide 11).
Bill = plant's original kWh at our assumed ToD tariff. Saving = 20% of peak-window kWh moved to solar hours.
Cost  = kit + 12 months of plan, before and with 18% GST. Needs data/ CSVs, see README."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, '.')
import numpy as np, pandas as pd
try: from fifty_plants import load
except ImportError: from fifty import load
rows = []
for n, (s, p, y) in load()[0].items():
    h = s.index.hour; k = s.values / 4
    pk, so = k[h >= 17].sum(), k[(h >= 9) & (h < 17)].sum(); ni = k.sum() - pk - so
    rows.append((n, (ni * 8 + so * 6.4 + pk * 9.6) / 1e5, .2 * pk * 3.2 / 1e5))
R = pd.DataFrame(rows, columns=['plant', 'bill_lakh', 'saving_lakh'])
if __name__ == '__main__':
    for lab, cost in (('before GST', .25 + 12 * .025), ('with 18% GST', 1.18 * (.25 + 12 * .025))):
        ok = R.saving_lakh >= cost; big = R.bill_lakh > 25
        print(f'{lab}: first-year cost Rs {cost:.3f} lakh | above Rs 25 L: {(ok&big).sum()} of {big.sum()} repay | below: {(ok&~big).sum()} of {(~big).sum()} | smallest bill that repays {R.bill_lakh[ok].min():.1f} L')
    print(R[(R.bill_lakh > 20)].sort_values('bill_lakh').round(2).to_string(index=False))
