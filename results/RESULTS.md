# UrjaKhata prototype: measured results

Generated 2026-12-24 18:27 by `python -m engine.run_pipeline`. All numbers below are produced by the code in this repo.

## Data
- Steel Industry Energy Consumption (UCI ML Repository, id 851): real plant meter data, 15-minute intervals, 35,040 rows, 2018-01-01 to 2018-12-31.
- Real readings from a steel plant (DAEWOO Steel, South Korea, 2018). Re-priced with an Indian ToD tariff and the CEA grid factor; faults in the detection test are planted.
- Assumptions: base energy rate ₹8.0/kWh; ToD solar 09-17 at 0.8x, peak 17-24 at 1.2x; CEA grid factor 0.71 tCO2/MWh; contract demand 720 kVA.

## 1. Energy ledger (full year, real data)
- 959.6 MWh, ₹71.6 lakh on the ToD tariff, 681.3 tCO2.
- 26% of energy falls in the peak window; energy-weighted power factor 0.883.

## 2. Health watch: fault-detection test
- Method: 10 runs; each plants 20 faults of each type (60 total) into the real Jul-Dec 2018 data, then scores alerts.
- Faults caught: **82%** on average (range 77%-87%).
  - Sustained over-consumption (+12-20% for 2 days): 51% caught, median 18.5 h to alert.
  - Load left on at night (60-120 kW): 100% caught, median 2.8 h to alert.
  - Capacitor bank failure (power factor collapse): 96% caught, median 1.2 h to alert.
- Average per run: 60 planted, 49.2 caught (TP), 10.8 missed (FN); 89.0 alerts raised, 51.1 matched a planted fault, 37.9 did not.
- Recall 82%, precision 56.5%, F1 0.67. Alerts not matched to a planted fault come from real behaviour in the data and cannot be confirmed without plant logs, so every one of them counts as false. If duplicate alerts are counted as false too, precision is 55.2%.
- Definitions: *caught*: a planted fault counts as caught when an alert of the same type overlaps its window (alert starts before the fault ends + 2 h and ends after the fault starts); *recall*: planted faults caught / planted faults; *precision*: event level, one alert per fault: caught faults / (caught faults + alerts touching no planted fault). Extra alerts on an already-caught fault are counted separately as duplicates. Every alert that touches no planted fault counts as false, even if real plant behaviour caused it; *runs*: each run plants faults on different, randomly chosen days of Jul-Dec 2018 (fixed seeds).
- Follow-up on the 37 alerts raised on untouched Jul-Dec data: the pattern cleared within 3 days for 28 and recurred for 9 (same clock hours on the next 3 days of real data; nobody acted in 2018, so this measures persistence, not savings).

## 3. Tariff optimiser (ToD)
- Moving 20% of peak-window energy into the same day's solar hours cuts the bill by **2.2% (₹1.61 lakh a year)** with total kWh unchanged.
- Shifted energy only goes into intervals with apparent-power (kVA) headroom below the warning level:

| Apparent demand | Before shift | After shift |
|---|---|---|
| Highest 15-min demand (kVA) | 701 | 701 |
| Intervals above warning (662 kVA) | 6 | 6 |
| Intervals above contract (720 kVA) | 0 | 0 |

- Sensitivity: 10% flexible → 1.1%; 20% flexible → 2.2%; 30% flexible → 3.4%.
- Demand guard: 6 intervals on 6 days crossed 662 kVA (92% of contract); maximum 701 kVA. These come from low power factor, not from the shift.
- Power factor: 39% of working intervals below 0.90. Preliminary estimate: an APFC panel of about 110 kVAR (95th percentile of the reactive gap) would hold 0.95; final sizing needs a site study.

## 4. Baseline for measurement & verification (IPMVP-inspired, whole facility)
- Model: shape(15-min slot, weekday) x trailing 7-day activity level. Trained 2018-01-01 to 2018-06-30, tested 2018-07-01 to 2018-12-31 (unseen).
- Monthly CV(RMSE) **9.9%**, NMBE -1.9% → within the ASHRAE Guideline 14 monthly limits (15% / ±5%).
- Hourly CV(RMSE) 71% → misses the 30% hourly limit. The dataset has no production (tonnage) record; the pilot adds the melt log for a production-adjusted baseline.
- Exploratory, not a G14-compliant baseline (it trains on 6 months, not 12), and not a certified M&V statement.

## 5. Simulated savings scenario (Jul-Dec 2018, real readings)

| Action | kWh saved | % of kWh | ₹ saved | % of bill | tCO2 avoided |
|---|---|---|---|---|---|
| Night idle trim only | 2,637 | 0.6% | 20,316 | 0.6% | 1.87 |
| ToD shift only | 0 | 0.0% | 68,130 | 2.1% | 0.00 |
| Both actions | 2,637 | 0.6% | 88,037 | 2.7% | 1.87 |

- Assumptions: night idle above the plant's own floor trimmed 30%; 20% of peak-window energy moved to solar hours. Output unchanged.
- The bill saving comes mostly from the ToD shift; the energy and carbon saving comes only from the night idle trim.
- Simulation on real data; not field-verified.

## Capability status

| Capability | Status |
|---|---|
| Energy ledger (kWh, ₹ at ToD, kgCO2) on real 15-min data | Built, measured |
| Baseline model + ASHRAE G14 accuracy checks | Built, measured |
| Fault detection (night load, capacitor bank, drift) | Built, tested on planted faults |
| ToD optimiser with kVA guard | Built, simulated |
| Per-tonne ledger (daily output entry) | Built; tonnage in demo is illustrative |
| Detect → acknowledge → done → verify workflow | Built in dashboard; supervisor replies simulated |
| Evidence report (printable) | Built |
| WhatsApp delivery, meter gateway, Schneider meter integration | Designed, not built |
| Field savings verification | Planned (pilot) |
