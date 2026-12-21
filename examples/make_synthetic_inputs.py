"""Create the SYNTHETIC stand-in tables used by the examples for tools 4 and 5.

Nothing written here is a measurement or a real heat-flow simulation. The files
exist only so the tools can be run end to end before real data are available.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(7)

# --- stand-in for fabricated cells: a few simulated designs, degraded and noised
dataset = pd.read_csv(HERE / "stage1_dataset" / "dataset.csv")
picked = dataset.sample(14, random_state=3).reset_index(drop=True)
design_columns = [c for c in picked.columns if c not in ("voc_V", "jsc_mA_cm2", "ff_pct", "pce_pct", "source", "conventions")]
gap_to_reality = 0.55 + 0.10 * (np.log10(picked["defect_density_cm3"]) - 12) / 5  # made-up, design-dependent
cells = picked[design_columns].copy()
cells["pce_measured_pct"] = np.clip(picked["pce_pct"] * gap_to_reality + rng.normal(0, 0.4, len(picked)), 0.1, None).round(2)
cells["note"] = "SYNTHETIC stand-in, not a measured cell"
cells.to_csv(HERE / "inputs" / "synthetic_measured_cells.csv", index=False, float_format="%.6g")

# --- candidate designs for the next fabrication round
dataset.drop(picked.index).sample(200, random_state=5)[design_columns].to_csv(
    HERE / "inputs" / "candidate_designs.csv", index=False, float_format="%.6g")

# --- stand-in for a set of heat-flow (CFD) runs of a mounted panel
n = 60
g = rng.uniform(100, 1100, n); ta = rng.uniform(5, 42, n); v = rng.uniform(0.3, 9, n)
tc = ta + g / (21.0 + 5.2 * v) + rng.normal(0, 0.6, n)  # made-up coefficients
pd.DataFrame({"irradiance_W_m2": g.round(1), "air_temp_C": ta.round(2), "wind_speed_m_s": v.round(2),
              "cell_temp_C": tc.round(2), "note": "SYNTHETIC stand-in, not a CFD result"}).to_csv(
    HERE / "inputs" / "synthetic_cfd_results.csv", index=False)
print("wrote synthetic stand-in inputs")
