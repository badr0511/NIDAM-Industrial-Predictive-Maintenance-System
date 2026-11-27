"""Shared constants and helpers for NIDAM (schema, prediction, rules, advice)."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

TARGET = "Machine failure"
MODE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # never used as inputs (leakage)
TYPE_ORDER = ["L", "M", "H"]
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC = FEATURES[1:]
STATUS_COLORS = {"Normal": "#3F6B4F", "Watch": "#B7791F", "Alert": "#A32636"}


def load_bundle(path: str | Path = "model.joblib") -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `python train.py` first.")
    return joblib.load(p)


def predict_proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Failure probability for each row. Column order is enforced here."""
    return bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]


def status_for(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "Alert"
    if prob >= 0.5 * threshold:
        return "Watch"
    return "Normal"


def reference_rules(row: dict) -> list[dict]:
    """Failure-mode rules from the AI4I 2020 dataset documentation.

    Explanatory only: they are NOT model inputs and do not drive the prediction.
    """
    air, proc = row["Air temperature [K]"], row["Process temperature [K]"]
    rpm, tq, wear = row["Rotational speed [rpm]"], row["Torque [Nm]"], row["Tool wear [min]"]
    power = tq * rpm * 2 * np.pi / 60
    strain_limit = {"L": 11000, "M": 12000, "H": 13000}[row["Type"]]
    return [
        dict(code="TWF", name="Tool wear failure", triggered=200 <= wear <= 240,
             detail=f"Tool wear {wear:.0f} min (risk window 200 to 240 min)"),
        dict(code="HDF", name="Heat dissipation failure", triggered=(proc - air) < 8.6 and rpm < 1380,
             detail=f"Temperature gap {proc - air:.1f} K (below 8.6 K) with {rpm:.0f} rpm (below 1380)"),
        dict(code="PWF", name="Power failure", triggered=power < 3500 or power > 9000,
             detail=f"Power {power:,.0f} W (safe band 3,500 to 9,000 W)"),
        dict(code="OSF", name="Overstrain failure", triggered=wear * tq > strain_limit,
             detail=f"Wear x torque = {wear * tq:,.0f} (limit {strain_limit:,} for type {row['Type']})"),
    ]


def recommendations(row: dict, prob: float, threshold: float, ranges: dict) -> list[tuple[str, str]]:
    """Plain-language maintenance guidance as (priority, text) pairs."""
    status = status_for(prob, threshold)
    out: list[tuple[str, str]] = []
    if status == "Alert":
        out.append(("Now", "Reduce load or stop the motor at the next safe point and have a technician inspect it before restart."))
    elif status == "Watch":
        out.append(("Soon", "Raise the monitoring frequency and bring forward the next inspection."))
    else:
        out.append(("Routine", "Keep running and follow the regular inspection plan."))

    for r in reference_rules(row):
        if r["triggered"]:
            tips = {
                "TWF": "Plan a tool change. Wear is inside the window where wear failures cluster.",
                "HDF": "Check cooling flow, fans and heat exchanger. The motor is not shedding heat at this speed.",
                "PWF": "Check supply, load coupling and drive settings. Mechanical power is outside its safe band.",
                "OSF": "Lower the cutting load or replace the worn tool. Combined wear and torque exceed the strain limit.",
            }
            out.append(("Soon" if status != "Alert" else "Now", f"{r['name']}: {tips[r['code']]}"))

    tq = row["Torque [Nm]"]
    if tq > ranges["Torque [Nm]"]["p99"]:
        out.append(("Soon", f"Torque of {tq:.1f} Nm is above the 99th percentile of historical data. Look for jams, misalignment or bearing friction."))
    if row["Air temperature [K]"] > ranges["Air temperature [K]"]["p99"]:
        out.append(("Soon", "Ambient air is unusually warm. Check ventilation around the unit."))
    return out
