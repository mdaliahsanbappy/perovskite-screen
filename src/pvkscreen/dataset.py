"""Tool 2: build one design dataset under one set of conventions.

Published simulation studies usually cover one absorber each, with their own
settings, so their results cannot be put side by side. This tool samples a
design space for several materials with the SAME ranges, units and model
settings, runs every design, and writes one table plus a "dataset card" that
records exactly how the table was produced.

It can also bring in results computed elsewhere (for example exported from a
drift-diffusion simulator) through a column map, so that outside results sit in
the same table with their source recorded.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from . import OUTPUT_COLUMNS, __version__
from .device import NUMERIC_FIELDS, Design, simulate

# physical bounds used by ``validate``
BOUNDS = {"voc_V": (0.0, 4.0), "jsc_mA_cm2": (0.0, 80.0), "ff_pct": (0.0, 100.0), "pce_pct": (0.0, 60.0)}


def load_space(path: str | Path) -> dict:
    """Read a design-space file. See examples/space.json for the format."""
    space = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("materials", "ranges"):
        if key not in space:
            raise ValueError(f"design space is missing '{key}'")
    for name, spec in space["ranges"].items():
        if name not in NUMERIC_FIELDS:
            raise ValueError(f"range given for unknown design field {name!r}")
        if spec["low"] <= 0 and spec.get("scale", "linear") == "log":
            raise ValueError(f"log range for {name} needs a positive lower bound")
        if not spec["low"] < spec["high"]:
            raise ValueError(f"range for {name} must have low < high")
    return space


def conventions_hash(space: dict) -> str:
    """Short fingerprint of the ranges and fixed settings used for a dataset."""
    blob = json.dumps({"ranges": space["ranges"], "fixed": space.get("fixed", {}),
                       "materials": space["materials"], "model": __version__}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def sample_designs(space: dict, n_per_material: int, seed: int = 0) -> pd.DataFrame:
    """Latin-hypercube sample of the ranges, repeated for every material."""
    names = list(space["ranges"])
    rows = []
    for index, (material, props) in enumerate(sorted(space["materials"].items())):
        unit = qmc.LatinHypercube(d=len(names), seed=seed + index).random(n_per_material)
        frame = {}
        for col, name in enumerate(names):
            spec = space["ranges"][name]
            if spec.get("scale", "linear") == "log":
                lo, hi = np.log10(spec["low"]), np.log10(spec["high"])
                frame[name] = 10 ** (lo + unit[:, col] * (hi - lo))
            else:
                frame[name] = spec["low"] + unit[:, col] * (spec["high"] - spec["low"])
        frame = pd.DataFrame(frame)
        for key, value in {**space.get("fixed", {}), **props}.items():
            if key not in NUMERIC_FIELDS:
                raise ValueError(f"unknown design field {key!r} for material {material}")
            if key not in frame:
                frame[key] = float(value)
        frame.insert(0, "material", material)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def run_designs(designs: pd.DataFrame) -> pd.DataFrame:
    """Run the device model on every row and append the four output columns."""
    defaults = asdict(Design())
    out = []
    for record in designs.to_dict("records"):
        params = {k: (float(v) if k in NUMERIC_FIELDS else v) for k, v in record.items() if k in defaults}
        result = simulate(Design.from_dict({**defaults, **params}))
        out.append([result.voc_V, result.jsc_mA_cm2, result.ff_pct, result.pce_pct])
    results = pd.DataFrame(out, columns=OUTPUT_COLUMNS, index=designs.index)
    return pd.concat([designs, results], axis=1)


def generate(space_path: str | Path, out_dir: str | Path, n_per_material: int = 500, seed: int = 0) -> dict:
    """Sample, simulate, write ``dataset.csv`` and ``dataset_card.json``."""
    space = load_space(space_path)
    data = run_designs(sample_designs(space, n_per_material, seed))
    data["source"] = f"pvkscreen-device {__version__}"
    data["conventions"] = conventions_hash(space)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_dir / "dataset.csv", index=False, float_format="%.6g")
    card = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": f"pvkscreen dataset generate {__version__}",
        "kind": "SIMULATED designs from the reduced-order device model; not measurements",
        "seed": seed, "rows": int(len(data)), "n_per_material": n_per_material,
        "materials": space["materials"], "ranges": space["ranges"], "fixed": space.get("fixed", {}),
        "conventions": conventions_hash(space),
        "outputs": {c: {"min": float(data[c].min()), "max": float(data[c].max())} for c in OUTPUT_COLUMNS},
    }
    (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def import_external(csv_path: str | Path, column_map: dict, source: str, out_path: str | Path) -> pd.DataFrame:
    """Rename the columns of an outside results table and label its source.

    ``column_map`` maps the outside column names to this package's names. The
    table must end up with ``material`` and at least ``pce_pct``.
    """
    data = pd.read_csv(csv_path).rename(columns=column_map)
    keep = [c for c in data.columns if c in NUMERIC_FIELDS + OUTPUT_COLUMNS + ["material"]]
    missing = {"material", "pce_pct"} - set(keep)
    if missing:
        raise ValueError(f"after mapping, the table still lacks: {', '.join(sorted(missing))}")
    data = data[keep].copy()
    data["source"] = source
    data["conventions"] = "external"
    problems = validate(data)
    if problems:
        raise ValueError("imported table failed validation: " + "; ".join(problems))
    data.to_csv(out_path, index=False, float_format="%.6g")
    return data


def combine(paths: list[str | Path], out_path: str | Path) -> pd.DataFrame:
    """Stack several dataset files into one, keeping each row's source."""
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    data.to_csv(out_path, index=False, float_format="%.6g")
    return data


def validate(data: pd.DataFrame) -> list[str]:
    """Return a list of problems found in a dataset (empty list means clean)."""
    problems = []
    if "material" not in data:
        problems.append("no 'material' column")
    for column, (low, high) in BOUNDS.items():
        if column in data:
            bad = int(((data[column] < low) | (data[column] > high) | data[column].isna()).sum())
            if bad:
                problems.append(f"{bad} row(s) with {column} outside [{low}, {high}] or missing")
    numeric = [c for c in data.columns if c in NUMERIC_FIELDS]
    for column in numeric:
        if (data[column] <= 0).any():
            problems.append(f"non-positive values in {column}")
    if numeric and "material" in data:
        dupes = int(data.duplicated(subset=["material"] + numeric).sum())
        if dupes:
            problems.append(f"{dupes} duplicated design(s)")
    if "conventions" in data and data["conventions"].nunique() > 1:
        problems.append("rows were produced under more than one set of conventions: "
                        + ", ".join(sorted(map(str, data["conventions"].unique()))))
    return problems
