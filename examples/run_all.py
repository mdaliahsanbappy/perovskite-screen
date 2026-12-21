"""Run every tool once on the example inputs and write the outputs next to this file."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from pvkscreen.cli import main  # noqa: E402

I, O = HERE / "inputs", HERE


def run(*args):
    print("\n$ pvkscreen " + " ".join(str(a) for a in args))
    try:
        main([str(a) for a in args])
    except SystemExit as stop:
        if stop.code not in (0, None):
            raise


# Tool 1: one design, and a sweep of defect density
run("device", "--design", I / "design_mid_gap.json", "--out", O / "tool1_device" / "jv_curve.csv")
run("device", "--design", I / "design_mid_gap.json", "--sweep", "defect_density_cm3", "1e12", "1e18", "7", "--log",
    "--out", O / "tool1_device" / "sweep_defect_density.csv")
# Tool 2: one dataset under one set of conventions
run("dataset", "generate", "--space", I / "space.json", "--out", O / "stage1_dataset", "--n", "400", "--seed", "0")
run("dataset", "validate", "--csv", O / "stage1_dataset" / "dataset.csv")
# Tool 3: train and test the model
run("surrogate", "train", "--dataset", O / "stage1_dataset" / "dataset.csv", "--out", O / "tool3_model")
# synthetic stand-ins for measured cells and CFD runs
runpy.run_path(str(HERE / "make_synthetic_inputs.py"), run_name="__main__")
# Tool 4: compare with "measured" cells, then choose the next ones
run("calibrate", "assess", "--model", O / "tool3_model" / "model.joblib",
    "--measured", I / "synthetic_measured_cells.csv", "--out", O / "tool4_calibration")
run("calibrate", "suggest", "--correction", O / "tool4_calibration" / "correction.joblib",
    "--candidates", I / "candidate_designs.csv", "--out", O / "tool4_calibration" / "next_cells.csv", "--n", "5")
# Tool 5: temperature model from CFD stand-in, then yearly energy in two synthetic climates
run("thermal", "fit-cfd", "--cfd", I / "synthetic_cfd_results.csv", "--out", O / "tool5_thermal" / "cfd_model.joblib")
designs = [I / "design_low_gap.json", I / "design_mid_gap.json", I / "design_high_gap.json"]
for label, lat, mean, swing in (("hot_humid", 30, 21, 16), ("cold_north", 45, 8, 28)):
    run("thermal", "demo-weather", "--latitude", lat, "--mean-temp", mean, "--seasonal-swing", swing,
        "--out", I / f"synthetic_weather_{label}.csv")
    run("thermal", "yield", "--design", *designs, "--weather", I / f"synthetic_weather_{label}.csv",
        "--out", O / "tool5_thermal" / label, "--model", "faiman")
run("thermal", "yield", "--design", *designs, "--weather", I / "synthetic_weather_hot_humid.csv",
    "--out", O / "tool5_thermal" / "hot_humid_learned", "--model", "learned",
    "--learned", O / "tool5_thermal" / "cfd_model.joblib")
