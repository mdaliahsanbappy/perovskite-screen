"""Command line for the five tools: device, dataset, surrogate, calibrate, thermal."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=float))


def _device(args) -> None:
    from .device import Design, Spectrum, jv_curve, simulate, sweep
    design = Design.from_json(args.design) if args.design else Design()
    spectrum = Spectrum.from_csv(args.spectrum) if args.spectrum else None
    if args.sweep:
        name, start, stop, count = args.sweep
        values = (np.logspace(np.log10(float(start)), np.log10(float(stop)), int(count)) if args.log
                  else np.linspace(float(start), float(stop), int(count)))
        table = pd.DataFrame(sweep(design, name, values, spectrum))
        if args.out:
            table.to_csv(args.out, index=False, float_format="%.6g")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
        return
    _print(simulate(design, spectrum).to_dict())
    if args.out:
        v, j = jv_curve(design, spectrum)
        pd.DataFrame({"voltage_V": v, "current_mA_cm2": j}).to_csv(args.out, index=False, float_format="%.6g")


def _dataset(args) -> None:
    from . import dataset
    if args.action == "generate":
        _print(dataset.generate(args.space, args.out, args.n, args.seed))
    elif args.action == "import":
        mapping = json.loads(Path(args.map).read_text(encoding="utf-8"))
        data = dataset.import_external(args.csv, mapping, args.source, args.out)
        print(f"imported {len(data)} rows from {args.source} -> {args.out}")
    elif args.action == "combine":
        print(f"combined {len(dataset.combine(args.csv, args.out))} rows -> {args.out}")
    elif args.action == "validate":
        problems = dataset.validate(pd.read_csv(args.csv))
        print("clean: no problems found" if not problems else "\n".join("PROBLEM: " + p for p in problems))
        sys.exit(1 if problems else 0)


def _surrogate(args) -> None:
    from . import surrogate
    if args.action == "train":
        report = surrogate.train(args.dataset, args.out, args.target, args.seed)
        print((Path(args.out) / "report.md").read_text(encoding="utf-8"))
        del report
    else:
        table = surrogate.predict(args.model, args.designs, args.out)
        print(f"wrote {len(table)} predictions -> {args.out}")


def _calibrate(args) -> None:
    from . import calibrate
    if args.action == "assess":
        _print(calibrate.assess(args.model, args.measured, args.out, args.column))
    else:
        top = calibrate.suggest(args.correction, args.candidates, args.out, args.n, args.strategy, args.kappa)
        print(top.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def _thermal(args) -> None:
    from . import thermal
    if args.action == "demo-weather":
        thermal.demo_weather(args.latitude, args.mean_temp, args.seasonal_swing, args.out, seed=args.seed)
        print(f"wrote SYNTHETIC clear-sky weather (not measured data) -> {args.out}")
    elif args.action == "fit-cfd":
        _print(thermal.fit_cfd_surrogate(args.cfd, args.out, args.seed))
    else:
        table = thermal.compare(args.design, args.weather, args.out, args.model, args.learned)
        shown = ["rank_by_energy", "design", "efficiency_at_test_condition_pct", "energy_kWh_m2",
                 "loss_from_heating_pct", "irradiance_weighted_cell_temp_C", "rank_by_test_efficiency"]
        print(table[shown].to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pvkscreen", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    tools = parser.add_subparsers(dest="tool", required=True)

    p = tools.add_parser("device", help="tool 1: simulate one design or sweep one parameter")
    p.add_argument("--design", help="design JSON file (defaults are used if omitted)")
    p.add_argument("--spectrum", help="CSV with wavelength_nm, irradiance_W_m2_nm")
    p.add_argument("--sweep", nargs=4, metavar=("PARAMETER", "START", "STOP", "COUNT"))
    p.add_argument("--log", action="store_true", help="space the sweep logarithmically")
    p.add_argument("--out", help="CSV for the J-V curve or the sweep table")
    p.set_defaults(run=_device)

    p = tools.add_parser("dataset", help="tool 2: build, import, combine or validate a design dataset")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("generate"); a.add_argument("--space", required=True); a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=500, help="designs per material"); a.add_argument("--seed", type=int, default=0)
    a = actions.add_parser("import"); a.add_argument("--csv", required=True); a.add_argument("--map", required=True)
    a.add_argument("--source", required=True); a.add_argument("--out", required=True)
    a = actions.add_parser("combine"); a.add_argument("--csv", nargs="+", required=True); a.add_argument("--out", required=True)
    a = actions.add_parser("validate"); a.add_argument("--csv", required=True)
    p.set_defaults(run=_dataset)

    p = tools.add_parser("surrogate", help="tool 3: train and apply the machine-learning model")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("train"); a.add_argument("--dataset", required=True); a.add_argument("--out", required=True)
    a.add_argument("--target", default="pce_pct"); a.add_argument("--seed", type=int, default=0)
    a = actions.add_parser("predict"); a.add_argument("--model", required=True)
    a.add_argument("--designs", required=True); a.add_argument("--out", required=True)
    p.set_defaults(run=_surrogate)

    p = tools.add_parser("calibrate", help="tool 4: compare with measured cells and choose the next ones")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("assess"); a.add_argument("--model", required=True); a.add_argument("--measured", required=True)
    a.add_argument("--out", required=True); a.add_argument("--column", default="pce_measured_pct")
    a = actions.add_parser("suggest"); a.add_argument("--correction", required=True)
    a.add_argument("--candidates", required=True); a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=5); a.add_argument("--kappa", type=float, default=1.5)
    a.add_argument("--strategy", choices=["best", "explore", "balanced"], default="balanced")
    p.set_defaults(run=_calibrate)

    p = tools.add_parser("thermal", help="tool 5: cell temperature and yearly energy in a climate")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("yield"); a.add_argument("--design", nargs="+", required=True)
    a.add_argument("--weather", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", choices=["noct", "faiman", "sandia", "learned"], default="faiman")
    a.add_argument("--learned", help="model file from 'thermal fit-cfd'")
    a = actions.add_parser("fit-cfd"); a.add_argument("--cfd", required=True); a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=0)
    a = actions.add_parser("demo-weather"); a.add_argument("--latitude", type=float, required=True)
    a.add_argument("--mean-temp", type=float, required=True); a.add_argument("--seasonal-swing", type=float, required=True)
    a.add_argument("--out", required=True); a.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=_thermal)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
