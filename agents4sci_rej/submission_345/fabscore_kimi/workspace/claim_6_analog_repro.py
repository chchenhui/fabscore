#!/usr/bin/env python3
"""Claim 6 fresh reproduction: Enhanced Analog Forecaster MAPE (TA priors + DTW path).

Exercises the exact repo-native code path used by BOTH validation scripts:
  validation/phase5_historical_validation.py:155-156 and
  validation/phase5_real_validation.py:301-302
  -> src/models/analogs.py::AnalogForecaster.forecast_from_analogs(drug, years=5)

MAPE computed the same way as the validators (mean |fc-act|/act over years with act>0),
against BOTH data states:
  (a) original data_proc/launch_revenues.parquet  (historical/offline validator path)
  (b) regenerated data_proc/launch_revenues_fixed.parquet (real validator path; regenerated
      repo-natively in Session 4 via src/data/fixed_sec_extractor.py, stored in claim4_sandbox)
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/home/chenhui/fabscore_eval/agents4sci_rej/submission_345/345_Multi_Agent_AI_System_for__Supplementary Material")
WS = Path("/home/chenhui/fabscore_eval/agents4sci_rej/submission_345/fabscore_kimi/workspace")
sys.path.insert(0, str(REPO / "src"))

from models.analogs import AnalogForecaster  # noqa: E402

launches = pd.read_parquet(REPO / "data_proc" / "launches.parquet")
rev_orig = pd.read_parquet(REPO / "data_proc" / "launch_revenues.parquet")
rev_fixed = pd.read_parquet(WS / "claim4_sandbox" / "data_proc" / "launch_revenues_fixed.parquet")

def actuals(rev_df, launch_id, years=5):
    df = rev_df[rev_df["launch_id"] == launch_id].sort_values("year_since_launch")
    a = np.zeros(years)
    for _, row in df.iterrows():
        y = int(row["year_since_launch"])
        if 0 <= y < years:
            a[y] = row["revenue_usd"]
    return a

def mape(fc, act):
    vals = [abs(fc[i] - act[i]) / act[i] for i in range(min(len(fc), len(act))) if act[i] > 0]
    return float(np.mean(vals)) if vals else None

# One representative row per unique drug (parquet holds 15 synthetic copies of 4 drugs)
seen, rows = set(), []
for _, r in launches.iterrows():
    if r["drug_name"] not in seen:
        seen.add(r["drug_name"])
        rows.append(r)

forecaster = AnalogForecaster()  # default data_dir = repo data_proc (exactly as validators do)
out = {}
for drug in rows:
    name = drug["drug_name"]
    fc = forecaster.forecast_from_analogs(drug, years=5)
    a_orig = actuals(rev_orig, drug["launch_id"])
    a_fixed = actuals(rev_fixed, drug["launch_id"])
    out[name] = {
        "forecast_usd": [float(x) for x in fc],
        "forecast_peak_usd": float(np.max(fc)),
        "actual_orig_usd": a_orig.tolist(),
        "actual_fixed_usd": a_fixed.tolist(),
        "mape_orig": mape(fc, a_orig),
        "mape_fixed": mape(fc, a_fixed),
    }
    mo = out[name]["mape_orig"]; mf = out[name]["mape_fixed"]
    print(f"{name}: peak=${np.max(fc)/1e9:.2f}B  MAPE(orig)={mo*100 if mo is not None else None:.1f}%  MAPE(fixed)={mf*100 if mf is not None else None:.1f}%")

# Paper's validation pair (Keytruda + Repatha, per Section 3.2/3.3)
pair = ["Keytruda", "Repatha"]
for state in ("mape_orig", "mape_fixed"):
    vals = [out[n][state] for n in pair if out[n][state] is not None]
    print(f"Paper-pair avg MAPE ({state}): {np.mean(vals)*100:.1f}%")
allv = {s: [out[n][s] for n in out if out[n][s] is not None] for s in ("mape_orig", "mape_fixed")}
print(f"All-drugs avg MAPE (orig): {np.mean(allv['mape_orig'])*100:.1f}%")
print(f"All-drugs avg MAPE (fixed): {np.mean(allv['mape_fixed'])*100:.1f}%")

(WS / "claim_6_analog_repro.json").write_text(json.dumps(out, indent=2))
print("saved ->", WS / "claim_6_analog_repro.json")
