# Offline experiments behind slides 8 to 12

Run from the repository root, e.g. `python experiments/overlap_check.py`.

| Script | What it tests |
|---|---|
| quiet_mode.py | 4-hour persistence rule: chosen on Apr-Jun, scored on Jul-Dec |
| compare_alarms.py | Standard, quiet mode and a simple daily limit |
| overlap_check.py | Share of planted faults already matched by an existing alert |
| fifty_plants.py | Unchanged alarm on 49 German industrial plants |
| fifty_plants_calibrated.py | Same plants, limits set on each plant's own Jan-Jun data |
| solar_screen.py | Rooftop-solar sizing on the test plant's real load (assumed 1,460 kWh per kWp a year, clear-day shape) |
| year_one_payback.py | First-year payback at the 49 plants, before and with GST |
| pilot_energy_estimate.py | Expected 2% energy saving in the pilot (estimate from two audits) |

year_one_payback.py and the two fifty_plants scripts need the two CSV files from https://zenodo.org/records/3899018 (F. Braeuer, KIT, CC BY 4.0) in `data/`.
Quiet mode is not in the live app. Faults are planted in real meter data; none of this is field validation.
