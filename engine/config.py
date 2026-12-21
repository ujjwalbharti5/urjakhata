"""UrjaKhata engine settings.

Every number here is either sourced or a labelled planning assumption.
Change them in one place and re-run `python -m engine.run_pipeline`.
"""

# --- Data -------------------------------------------------------------------
DATA_FILE = "data/Steel_industry_data.csv"   # UCI dataset 851 (real plant, 15-min, 2018)
INTERVAL_MIN = 15
TRAIN_END = "2018-07-01"   # Jan–Jun trains the baseline, Jul–Dec is the unseen test period

# --- Tariff (assumption, shaped on India's ToD rules) -------------------------
# Electricity (Rights of Consumers) Amendment Rules 2023: solar hours >= 20% cheaper,
# C&I peak >= 1.2x normal. Window shape follows Maharashtra's C&I schedule
# (solar 09-17, peak 17-24). The base rate is a team assumption.
BASE_RATE_INR_PER_KWH = 8.0
TOD_WINDOWS = [
    # (name, start_hour, end_hour, multiplier)
    ("night", 0, 9, 1.00),
    ("solar", 9, 17, 0.80),
    ("peak", 17, 24, 1.20),
]

# --- Carbon -----------------------------------------------------------------
# CEA CO2 Baseline Database v21.0 (FY 2024-25): 0.710 tCO2/MWh
GRID_EF_T_PER_MWH = 0.710

# --- Demand -----------------------------------------------------------------
# Contract demand assumption: 720 kVA (the plant's highest 15-min draw in the data is ~700 kVA).
CONTRACT_KVA = 720
DEMAND_GUARD_SHARE = 0.92        # warn when 15-min kVA crosses 92% of contract

# --- Power factor -----------------------------------------------------------
PF_TARGET = 0.95                 # many DISCOMs reward PF above ~0.95 and penalise below 0.90

# --- Load shifting (assumption) ----------------------------------------------
# Share of peak-window energy that is flexible (compressor charging, grinding,
# shot-blast, pumping). Validated per plant in the pilot.
FLEXIBLE_SHARE_OF_PEAK = 0.20

# --- Waste the coach targets (assumption) ------------------------------------
# Idle load above the plant's own low-load floor at nights/weekends that the
# coach asks the floor to switch off.
IDLE_CUT_SHARE = 0.30

# --- Fault-injection test ----------------------------------------------------
RANDOM_SEED = 7
N_FAULTS_PER_TYPE = 20
