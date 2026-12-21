"""Tests for the five tools. Run with: pytest"""
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from pvkscreen import calibrate, dataset, surrogate, thermal
from pvkscreen.device import Design, Spectrum, jv_curve, simulate, sweep

IDEAL = dict(defect_density_cm3=1e6, interface_defect_density_cm2=1.0, series_resistance_ohm_cm2=1e-6,
             shunt_resistance_ohm_cm2=1e12, absorption_coeff_cm=1e7, etl_band_gap_eV=4.4, etl_thickness_nm=1,
             htl_thickness_nm=1, etl_doping_cm3=1e20, htl_doping_cm3=1e20, htl_mobility_cm2_Vs=10)

SPACE = {
    "materials": {"m1": {"band_gap_eV": 1.2}, "m2": {"band_gap_eV": 1.5}, "m3": {"band_gap_eV": 1.8}},
    "ranges": {"thickness_nm": {"low": 100, "high": 1200},
               "defect_density_cm3": {"low": 1e12, "high": 1e17, "scale": "log"},
               "interface_defect_density_cm2": {"low": 1e9, "high": 1e13, "scale": "log"}},
}


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("pvk")
    (root / "space.json").write_text(json.dumps(SPACE))
    dataset.generate(root / "space.json", root / "data", n_per_material=150, seed=1)
    surrogate.train(root / "data" / "dataset.csv", root / "model", seed=1)
    return root


# ---------------------------------------------------------------- tool 1
def test_radiative_limit_is_near_the_detailed_balance_limit():
    best = max(simulate(Design(band_gap_eV=g, **IDEAL)).pce_pct for g in (1.1, 1.2, 1.3, 1.4))
    assert 29.0 < best < 33.5  # about 31% for a 5778 K blackbody sun


def test_no_design_beats_the_radiative_limit():
    limit = simulate(Design(band_gap_eV=1.3, **IDEAL)).pce_pct
    assert simulate(Design(band_gap_eV=1.3)).pce_pct < limit


def test_more_defects_lower_the_efficiency():
    rows = sweep(Design(), "defect_density_cm3", [1e12, 1e14, 1e16, 1e18])
    efficiencies = [r["pce_pct"] for r in rows]
    assert efficiencies == sorted(efficiencies, reverse=True)


def test_interface_defects_lower_the_voltage():
    rows = sweep(Design(), "interface_defect_density_cm2", [1e8, 1e11, 1e14])
    assert rows[0]["voc_V"] > rows[1]["voc_V"] > rows[2]["voc_V"]


def test_heat_lowers_voltage_and_efficiency():
    cool, hot = simulate(Design(temperature_K=290)), simulate(Design(temperature_K=350))
    assert hot.voc_V < cool.voc_V and hot.pce_pct < cool.pce_pct


def test_current_scales_with_irradiance():
    full, half = simulate(Design()), simulate(Design(irradiance_W_m2=500))
    assert half.jsc_mA_cm2 == pytest.approx(full.jsc_mA_cm2 / 2, rel=0.01)


def test_jv_curve_endpoints_match_figures_of_merit():
    result = simulate(Design())
    voltage, current = jv_curve(Design())
    assert voltage[-1] == pytest.approx(result.voc_V, abs=1e-3)
    assert np.interp(0.0, voltage, current) == pytest.approx(result.jsc_mA_cm2, rel=1e-3)


def test_spectrum_integrates_to_requested_irradiance():
    s = Spectrum.blackbody(800.0)
    assert np.trapezoid(s.flux * s.energy_eV * 1.602176634e-19, s.energy_eV) == pytest.approx(800.0, rel=1e-6)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        simulate(Design(thickness_nm=-5))
    with pytest.raises(ValueError):
        Design.from_dict({"thicknes_nm": 300})


# ---------------------------------------------------------------- tool 2
def test_dataset_is_reproducible_and_clean(workdir):
    data = pd.read_csv(workdir / "data" / "dataset.csv")
    assert len(data) == 450 and set(data["material"]) == {"m1", "m2", "m3"}
    assert dataset.validate(data) == []
    again = dataset.run_designs(dataset.sample_designs(SPACE, 150, seed=1))
    assert np.allclose(again["pce_pct"], data["pce_pct"], rtol=1e-4)
    card = json.loads((workdir / "data" / "dataset_card.json").read_text())
    assert card["rows"] == 450 and "SIMULATED" in card["kind"]


def test_validate_reports_problems(workdir):
    data = pd.read_csv(workdir / "data" / "dataset.csv")
    data.loc[0, "ff_pct"] = 140.0
    data = pd.concat([data, data.iloc[[5]]], ignore_index=True)
    problems = " ".join(dataset.validate(data))
    assert "ff_pct" in problems and "duplicated" in problems


def test_import_external_maps_columns_and_labels_source(workdir):
    outside = pd.DataFrame({"Absorber": ["x", "x"], "t (nm)": [300, 600], "PCE": [12.0, 14.5]})
    outside.to_csv(workdir / "outside.csv", index=False)
    data = dataset.import_external(workdir / "outside.csv", {"Absorber": "material", "t (nm)": "thickness_nm",
                                                             "PCE": "pce_pct"}, "other-simulator", workdir / "in.csv")
    assert list(data["source"].unique()) == ["other-simulator"]
    with pytest.raises(ValueError):
        dataset.import_external(workdir / "outside.csv", {"PCE": "pce_pct"}, "x", workdir / "bad.csv")


# ---------------------------------------------------------------- tool 3
def test_model_reproduces_the_simulator(workdir):
    report = json.loads((workdir / "model" / "report.json").read_text())
    assert report["models"]["random_forest"]["test_split"]["r2"] > 0.85
    assert "leave_one_material_out" in report["models"]["random_forest"]
    assert report["feature_importance"][0]["feature"] == "defect_density_cm3"


def test_predictions_carry_uncertainty_and_range_flag(workdir):
    model = surrogate.Surrogate.load(workdir / "model" / "model.joblib")
    designs = pd.read_csv(workdir / "data" / "dataset.csv").head(5).copy()
    designs.loc[0, "thickness_nm"] = 9000.0
    out = model.predict(designs)
    assert (out["pce_pct_std"] >= 0).all()
    assert bool(out["outside_training_range"].iloc[0]) and not out["outside_training_range"].iloc[1:].any()


# ---------------------------------------------------------------- tool 4
def test_correction_recovers_a_known_offset(workdir):
    data = pd.read_csv(workdir / "data" / "dataset.csv").sample(12, random_state=2)
    cells = data.drop(columns=["voc_V", "jsc_mA_cm2", "ff_pct"]).copy()
    cells["pce_measured_pct"] = cells.pop("pce_pct") - 4.0
    cells.to_csv(workdir / "cells.csv", index=False)
    report = calibrate.assess(workdir / "model" / "model.joblib", workdir / "cells.csv", workdir / "cal")
    assert report["before_correction"]["mean_bias_measured_minus_predicted"] == pytest.approx(-4.0, abs=1.0)
    assert report["correction_helps"] is True
    assert report["after_correction_leave_one_out"]["mean_absolute_error"] < 2.0


def test_suggest_returns_ranked_designs(workdir):
    candidates = pd.read_csv(workdir / "data" / "dataset.csv").drop(columns=["pce_pct"]).head(60)
    candidates.to_csv(workdir / "candidates.csv", index=False)
    top = calibrate.suggest(workdir / "cal" / "correction.joblib", workdir / "candidates.csv", workdir / "next.csv", n=4)
    assert list(top["rank"]) == [1, 2, 3, 4] and top["score"].is_monotonic_decreasing


def test_few_cells_fall_back_to_constant_offset(workdir):
    model = surrogate.Surrogate.load(workdir / "model" / "model.joblib")
    cells = pd.read_csv(workdir / "cells.csv").head(3)
    correction = calibrate.Correction(model).fit(cells, "pce_measured_pct")
    assert correction.gp is None and correction.offset == pytest.approx(-4.0, abs=1.5)


# ---------------------------------------------------------------- tool 5
def test_published_temperature_formulas():
    assert thermal.cell_temperature(800, 20, 1, "noct") == pytest.approx(45.0)
    assert thermal.cell_temperature(1000, 25, 1, "faiman") == pytest.approx(25 + 1000 / (25.0 + 6.84))
    assert thermal.cell_temperature(1000, 25, 0, "sandia") == pytest.approx(1000 * np.exp(-3.56) + 25 + 3.0)


def test_wind_cools_the_panel():
    calm, windy = (thermal.cell_temperature(900, 30, v, "faiman") for v in (0.5, 8.0))
    assert windy < calm


def test_hot_climate_loses_more_to_heating(tmp_path):
    hot = thermal.demo_weather(30, 24, 14, tmp_path / "hot.csv")
    cold = thermal.demo_weather(48, 5, 26, tmp_path / "cold.csv")
    a, b = thermal.annual_yield(Design(), hot), thermal.annual_yield(Design(), cold)
    assert a["loss_from_heating_pct"] > b["loss_from_heating_pct"]
    assert 0 < a["energy_kWh_m2"] < a["insolation_kWh_m2"]


def test_cfd_fit_recovers_coefficients(tmp_path):
    rng = np.random.default_rng(0)
    g, ta, v = rng.uniform(100, 1100, 80), rng.uniform(0, 40, 80), rng.uniform(0.5, 9, 80)
    pd.DataFrame({"irradiance_W_m2": g, "air_temp_C": ta, "wind_speed_m_s": v,
                  "cell_temp_C": ta + g / (30.0 + 4.0 * v)}).to_csv(tmp_path / "cfd.csv", index=False)
    report = thermal.fit_cfd_surrogate(tmp_path / "cfd.csv", tmp_path / "t.joblib")
    assert report["chosen"] == "physical"
    assert report["coefficients"]["u0_W_m2K"] == pytest.approx(30.0, rel=0.02)
    import joblib
    learned = joblib.load(tmp_path / "t.joblib")
    assert thermal.cell_temperature(800, 25, 2, "learned", learned) == pytest.approx(25 + 800 / 38.0, abs=0.2)


def test_design_round_trips_through_json(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps(asdict(Design(band_gap_eV=1.6))))
    assert Design.from_json(path).band_gap_eV == 1.6
