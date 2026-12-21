"""Tool 5: panel operating temperature and yearly energy in a given climate.

Efficiency is quoted at one test temperature, but a panel outdoors runs much
hotter on a summer afternoon. This tool

1. estimates cell temperature hour by hour from weather data, using a published
   empirical model or a model learned from heat-flow (CFD) simulation results;
2. evaluates the device model at each hour's irradiance and temperature;
3. adds up the year, so designs are compared on energy delivered in a climate
   and not only on efficiency at the test condition.

Weather input is a CSV with irradiance (W/m2), air temperature (deg C) and wind
speed (m/s). The irradiance column is used as the irradiance in the plane of the
panel; for a tilted panel supply plane-of-array irradiance.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

from . import __version__
from .device import Design, Spectrum, simulate

# Published empirical coefficients.
NOCT_DEFAULT_C = 45.0  # nominal operating cell temperature
FAIMAN_U0, FAIMAN_U1 = 25.0, 6.84  # W/m2K and W s/m3K (Faiman, 2008)
SANDIA_A, SANDIA_B, SANDIA_DT = -3.56, -0.075, 3.0  # open rack, glass/polymer (King et al., 2004)

CFD_FEATURES = ["irradiance_W_m2", "air_temp_C", "wind_speed_m_s"]
CFD_TARGET = "cell_temp_C"


def cell_temperature(irradiance, air_temp_C, wind_speed, model: str = "faiman", learned=None, noct_C=NOCT_DEFAULT_C):
    """Cell temperature in deg C for arrays of weather values."""
    g, ta, v = (np.asarray(a, float) for a in (irradiance, air_temp_C, wind_speed))
    if model == "noct":
        return ta + (noct_C - 20.0) / 800.0 * g
    if model == "faiman":
        return ta + g / (FAIMAN_U0 + FAIMAN_U1 * v)
    if model == "sandia":
        module = g * np.exp(SANDIA_A + SANDIA_B * v) + ta
        return module + g / 1000.0 * SANDIA_DT
    if model == "learned":
        if learned is None:
            raise ValueError("model 'learned' needs a model file from 'thermal fit-cfd'")
        if learned["kind"] == "physical":
            u0, u1 = learned["coefficients"]
            return ta + g / (u0 + u1 * v)
        return learned["model"].predict(np.column_stack([g, ta, v]))
    raise ValueError("temperature model must be noct, faiman, sandia or learned")


def fit_cfd_surrogate(cfd_csv: str | Path, out_path: str | Path, seed: int = 0) -> dict:
    """Learn cell temperature from a table of heat-flow simulation results.

    The table needs irradiance_W_m2, air_temp_C, wind_speed_m_s and cell_temp_C.
    Each row is one finished simulation. Two models are fitted and compared by
    cross-validation: the two-coefficient heat-balance form with its coefficients
    learned from the simulations, and a Random Forest. The more accurate one is
    saved and replaces the empirical formulas for the panel that was simulated.
    """
    data = pd.read_csv(cfd_csv)
    missing = [c for c in CFD_FEATURES + [CFD_TARGET] if c not in data]
    if missing:
        raise ValueError(f"CFD table is missing column(s): {', '.join(missing)}")
    x, y = data[CFD_FEATURES].to_numpy(float), data[CFD_TARGET].to_numpy(float)
    forest = RandomForestRegressor(n_estimators=300, random_state=seed)
    report = {"generator": f"pvkscreen thermal fit-cfd {__version__}", "simulations": int(len(data))}
    chosen = "physical"
    if len(data) >= 10:
        folds = KFold(5, shuffle=True, random_state=seed)
        held_forest = cross_val_predict(forest, x, y, cv=folds)
        held_physical = np.empty(len(y))
        for train_idx, test_idx in folds.split(x):
            u0, u1 = _fit_physical(x[train_idx], y[train_idx])
            held_physical[test_idx] = _physical(x[test_idx], u0, u1)
        report["cross_validation_5fold"] = {
            "physical_form": {"r2": float(r2_score(y, held_physical)),
                              "mean_absolute_error_C": float(mean_absolute_error(y, held_physical))},
            "random_forest": {"r2": float(r2_score(y, held_forest)),
                              "mean_absolute_error_C": float(mean_absolute_error(y, held_forest))}}
        scores = report["cross_validation_5fold"]
        if scores["random_forest"]["mean_absolute_error_C"] < scores["physical_form"]["mean_absolute_error_C"]:
            chosen = "random_forest"
    else:
        report["warning"] = "fewer than 10 simulations: accuracy could not be cross-validated"
    report["chosen"] = chosen
    report["training_range"] = {c: [float(data[c].min()), float(data[c].max())] for c in CFD_FEATURES}
    saved = {"kind": chosen, "report": report}
    if chosen == "physical":
        u0, u1 = _fit_physical(x, y)
        saved["coefficients"] = (u0, u1)
        report["coefficients"] = {"u0_W_m2K": u0, "u1_W_s_m3K": u1}
    else:
        saved["model"] = forest.fit(x, y)
    joblib.dump(saved, out_path)
    return report


def _physical(x: np.ndarray, u0: float, u1: float) -> np.ndarray:
    """Heat-balance form: cell = air + irradiance / (u0 + u1 * wind)."""
    return x[:, 1] + x[:, 0] / (u0 + u1 * x[:, 2])


def _fit_physical(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    (u0, u1), _ = curve_fit(_physical, x, y, p0=(FAIMAN_U0, FAIMAN_U1), bounds=([1.0, 0.0], [200.0, 100.0]))
    return float(u0), float(u1)


def efficiency_map(design: Design, spectrum: Spectrum | None = None,
                   irradiances=(50, 200, 400, 600, 800, 1000, 1200), temps_C=(-20, 0, 20, 40, 60, 80, 100)):
    """Interpolator giving efficiency (fraction) at any irradiance and cell temperature."""
    grid = np.empty((len(irradiances), len(temps_C)))
    base = asdict(design)
    for i, g in enumerate(irradiances):
        for j, t in enumerate(temps_C):
            d = Design.from_dict({**base, "irradiance_W_m2": float(g), "temperature_K": t + 273.15})
            grid[i, j] = simulate(d, spectrum).pce_pct / 100.0
    return RegularGridInterpolator((np.asarray(irradiances, float), np.asarray(temps_C, float)), grid,
                                   bounds_error=False, fill_value=None)


def annual_yield(design: Design, weather: pd.DataFrame, model: str = "faiman", learned=None,
                 columns: dict | None = None, hours_per_row: float = 1.0) -> dict:
    """Energy per square metre over the weather record, with and without heating."""
    cols = {"irradiance": "ghi", "air_temp": "temp_air", "wind": "wind_speed", **(columns or {})}
    for key, name in cols.items():
        if name not in weather:
            raise ValueError(f"weather table has no '{name}' column for {key}")
    g = weather[cols["irradiance"]].to_numpy(float)
    ta = weather[cols["air_temp"]].to_numpy(float)
    v = np.clip(weather[cols["wind"]].to_numpy(float), 0.0, None)
    lit = g > 10.0
    tc = cell_temperature(g[lit], ta[lit], v[lit], model, learned)
    eta = efficiency_map(design)
    g_lit = np.clip(g[lit], 50.0, 1200.0)
    energy = float(np.sum(g[lit] * eta(np.column_stack([g_lit, np.clip(tc, -20, 100)]))) * hours_per_row / 1000.0)
    at_25 = float(np.sum(g[lit] * eta(np.column_stack([g_lit, np.full(lit.sum(), 25.0)]))) * hours_per_row / 1000.0)
    insolation = float(g[lit].sum() * hours_per_row / 1000.0)
    return {
        "material": design.material,
        "efficiency_at_test_condition_pct": float(eta([[1000.0, 25.0]])[0] * 100.0),
        "insolation_kWh_m2": insolation,
        "energy_kWh_m2": energy,
        "energy_if_always_25C_kWh_m2": at_25,
        "loss_from_heating_pct": (1.0 - energy / at_25) * 100.0 if at_25 > 0 else 0.0,
        "average_efficiency_in_use_pct": energy / insolation * 100.0 if insolation > 0 else 0.0,
        "irradiance_weighted_cell_temp_C": float(np.sum(tc * g[lit]) / g[lit].sum()) if lit.any() else float("nan"),
        "peak_cell_temp_C": float(tc.max()) if lit.any() else float("nan"),
        "temperature_model": model, "rows_used": int(lit.sum()),
    }


def compare(design_paths: list[str | Path], weather_csv: str | Path, out_dir: str | Path, model: str = "faiman",
            learned_path: str | Path | None = None, columns: dict | None = None) -> pd.DataFrame:
    """Rank several designs by yearly energy in one climate."""
    weather = pd.read_csv(weather_csv)
    learned = joblib.load(learned_path) if learned_path else None
    rows = []
    for path in design_paths:
        row = annual_yield(Design.from_json(path), weather, model, learned, columns)
        row = {"design": Path(path).stem, **row}
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("energy_kWh_m2", ascending=False).reset_index(drop=True)
    table.insert(0, "rank_by_energy", range(1, len(table) + 1))
    table["rank_by_test_efficiency"] = table["efficiency_at_test_condition_pct"].rank(ascending=False).astype(int)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "yield_comparison.csv", index=False, float_format="%.5g")
    (out_dir / "yield_comparison.json").write_text(
        json.dumps({"generator": f"pvkscreen thermal yield {__version__}", "weather": Path(weather_csv).name,
                    "results": json.loads(table.to_json(orient="records"))}, indent=2), encoding="utf-8")
    return table


def demo_weather(latitude_deg: float, mean_temp_C: float, seasonal_swing_C: float, out_csv: str | Path,
                 daily_swing_C: float = 10.0, mean_wind_m_s: float = 3.0, seed: int = 0) -> pd.DataFrame:
    """Write a SYNTHETIC clear-sky year for trying the tool out.

    Irradiance uses the Haurwitz clear-sky formula. Temperature is a seasonal
    plus a daily sine wave and wind is random about a mean. There are no clouds.
    This is not weather data: use a measured or typical-year file for results.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(8760)
    day, hour = hours // 24, hours % 24 + 0.5
    decl = np.radians(23.45) * np.sin(2 * math.pi * (284 + day + 1) / 365.0)
    lat = math.radians(latitude_deg)
    cos_z = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(np.radians(15.0 * (hour - 12.0)))
    cos_z = np.clip(cos_z, 0.0, None)
    ghi = np.where(cos_z > 0.01, 1098.0 * cos_z * np.exp(-0.057 / np.maximum(cos_z, 0.01)), 0.0)
    season = -np.cos(2 * math.pi * (day - 15) / 365.0) * (1 if latitude_deg >= 0 else -1)
    temp = mean_temp_C + seasonal_swing_C / 2 * season + daily_swing_C / 2 * np.sin(2 * math.pi * (hour - 9) / 24.0)
    wind = np.clip(rng.normal(mean_wind_m_s, 1.2, size=8760), 0.2, None)
    frame = pd.DataFrame({"hour_of_year": hours, "ghi": ghi.round(1), "temp_air": temp.round(2),
                          "wind_speed": wind.round(2)})
    frame.to_csv(out_csv, index=False)
    return frame
