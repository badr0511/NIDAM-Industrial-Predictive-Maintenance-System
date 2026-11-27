"""Telemetry simulator for one critical industrial motor, in the AI4I 2020 row format.

Scenarios: normal, stress (ramps toward failure), manual (caller supplies values).
CLI demo: python simulator.py --scenario stress --steps 12 [--model model.joblib]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from core import FEATURES, NUMERIC

SCENARIOS = {"normal": "Normal operation", "stress": "Stress scenario", "manual": "Manual"}
COLUMNS = ["UDI", "Product ID", "Type"] + NUMERIC
LIMITS = {  # dataset ranges, used for clipping and slider bounds
    "Air temperature [K]": (295.3, 304.5),
    "Process temperature [K]": (305.7, 313.8),
    "Rotational speed [rpm]": (1168, 2886),
    "Torque [Nm]": (3.8, 76.6),
    "Tool wear [min]": (0, 253),
}
RAMP_STEPS = 12


class MotorSimulator:
    def __init__(self, unit_type: str = "M", seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.unit_type = unit_type
        self.scenario = "normal"
        self.udi = 0
        self._k = 0
        self.air = 300.0
        self.wear = 30.0

    def set_scenario(self, name: str) -> None:
        if name == self.scenario:
            return
        self.scenario, self._k = name, 0
        if name == "stress":
            self.wear = max(self.wear, 150.0)   # worn tool going into the stress run
        elif name == "normal":
            self.wear, self.air = min(self.wear, 60.0), 300.0  # tool changed, unit cooled

    def _record(self, values: dict, advance: bool = True) -> dict:
        if advance:
            self.udi += 1
        udi = self.udi if advance else self.udi + 1
        row = {"UDI": udi, "Product ID": f"{self.unit_type}{14850 + udi}", "Type": self.unit_type}
        for f in NUMERIC:
            lo, hi = LIMITS[f]
            v = float(np.clip(values[f], lo, hi))
            row[f] = int(round(v)) if f in ("Rotational speed [rpm]", "Tool wear [min]") else round(v, 1)
        return row

    def step(self) -> dict:
        """Advance one telemetry step for the active (non-manual) scenario."""
        r = self.rng
        self._k += 1
        s = min(1.0, self._k / RAMP_STEPS) if self.scenario == "stress" else 0.0
        self.air += 0.3 * ((300.0 + 2.5 * s) - self.air) + r.normal(0, 0.12)
        process = self.air + 10.0 - 2.0 * s + r.normal(0, 0.25)
        torque = 40.0 + 24.0 * s + r.normal(0, 3.0)
        power = r.normal(6400, 250)                         # roughly constant shaft power
        rpm = power / (max(torque, 5.0) * 2 * np.pi / 60)   # so rpm falls as torque rises
        self.wear += r.uniform(5, 8) if self.scenario == "stress" else r.uniform(0.8, 2.0)
        return self._record({"Air temperature [K]": self.air, "Process temperature [K]": process,
                             "Rotational speed [rpm]": rpm, "Torque [Nm]": torque,
                             "Tool wear [min]": self.wear})

    def manual_row(self, values: dict, advance: bool = False) -> dict:
        """Row from user-chosen values. advance=False previews without consuming a UDI."""
        return self._record(values, advance=advance)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["normal", "stress"], default="stress")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--type", default="M", choices=["L", "M", "H"])
    ap.add_argument("--model", default=None, help="optional model.joblib to add predictions")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    sim = MotorSimulator(a.type, a.seed)
    sim.set_scenario(a.scenario)
    df = pd.DataFrame([sim.step() for _ in range(a.steps)])
    if a.model:
        from core import load_bundle, predict_proba, status_for
        b = load_bundle(a.model)
        df["Failure probability"] = predict_proba(b, df).round(3)
        df["Machine failure (pred)"] = (df["Failure probability"] >= b["threshold"]).astype(int)
        df["Status"] = [status_for(p, b["threshold"]) for p in df["Failure probability"]]
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
