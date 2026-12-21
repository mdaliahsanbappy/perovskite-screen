"""Tool 4: check the model against measured cells and learn from the gap.

A model trained on simulation describes the simulator. This tool takes a table
of fabricated cells (design parameters plus measured efficiency) and

1. reports how well the model's predictions agree with measurement, in value
   and, more importantly for screening, in RANK ORDER;
2. fits a correction to the difference between measured and predicted values,
   and reports by leave-one-out whether the correction actually helps;
3. proposes which design to fabricate next, so that each new cell is either a
   likely good one or one that teaches the model the most.

With fewer than five measured cells only a constant offset is fitted.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from . import __version__
from .surrogate import Surrogate, build_matrix

MIN_POINTS_FOR_GP = 5


class Correction:
    """Measured-minus-predicted, modelled as a Gaussian process over the design."""

    def __init__(self, surrogate: Surrogate):
        self.surrogate = surrogate
        self.scaler = None
        self.gp = None
        self.offset = 0.0
        self.residual_std = 0.0
        self.n = 0
        self.version = __version__

    def _x(self, data: pd.DataFrame) -> np.ndarray:
        return build_matrix(data, self.surrogate.features, self.surrogate.logged)

    def fit(self, measured: pd.DataFrame, measured_column: str) -> "Correction":
        predicted = self.surrogate.predict(measured).iloc[:, 0].to_numpy()
        residual = measured[measured_column].to_numpy(float) - predicted
        self.n = len(residual)
        self.offset = float(residual.mean())
        self.residual_std = float(residual.std(ddof=1)) if self.n > 1 else 0.0
        if self.n >= MIN_POINTS_FOR_GP:
            self.scaler = StandardScaler().fit(self._x(measured))
            kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(len(self.surrogate.features))) + WhiteKernel(0.1)
            self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2,
                                               random_state=0)
            with warnings.catch_warnings():
                # with a handful of cells the fit often sits on a kernel bound; that is expected
                warnings.simplefilter("ignore", ConvergenceWarning)
                self.gp.fit(self.scaler.transform(self._x(measured)), residual - self.offset)
        return self

    def predict(self, designs: pd.DataFrame) -> pd.DataFrame:
        base = self.surrogate.predict(designs)
        raw, tree_std = base.iloc[:, 0].to_numpy(), base.iloc[:, 1].to_numpy()
        if self.gp is not None:
            shift, gp_std = self.gp.predict(self.scaler.transform(self._x(designs)), return_std=True)
            shift = shift + self.offset
        else:
            shift, gp_std = np.full(len(designs), self.offset), np.full(len(designs), self.residual_std)
        return pd.DataFrame({"predicted_simulation": raw, "correction": shift,
                             "predicted_corrected": raw + shift,
                             "uncertainty": np.sqrt(tree_std**2 + gp_std**2),
                             "outside_training_range": base["outside_training_range"].to_numpy()},
                            index=designs.index)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Correction":
        return joblib.load(path)


def _agreement(measured: np.ndarray, predicted: np.ndarray) -> dict:
    out = {"mean_absolute_error": float(np.abs(measured - predicted).mean()),
           "mean_bias_measured_minus_predicted": float((measured - predicted).mean())}
    if len(measured) >= 3 and np.ptp(measured) > 0 and np.ptp(predicted) > 0:
        out["spearman_rank_correlation"] = float(spearmanr(measured, predicted).statistic)
        out["kendall_tau"] = float(kendalltau(measured, predicted).statistic)
    return out


def assess(model_path: str | Path, measured_csv: str | Path, out_dir: str | Path,
           measured_column: str = "pce_measured_pct") -> dict:
    """Compare predictions with measurements, fit and test a correction."""
    surrogate = Surrogate.load(model_path)
    measured = pd.read_csv(measured_csv)
    if measured_column not in measured:
        raise ValueError(f"measured table needs a '{measured_column}' column")
    y = measured[measured_column].to_numpy(float)
    predicted = surrogate.predict(measured).iloc[:, 0].to_numpy()
    report = {"generator": f"pvkscreen calibrate assess {__version__}", "measured_cells": int(len(y)),
              "before_correction": _agreement(y, predicted)}

    # honest test of the correction: predict each cell from all the others
    if len(y) >= 3:
        held = np.empty(len(y))
        for i in range(len(y)):
            rest = measured.drop(measured.index[i])
            held[i] = Correction(surrogate).fit(rest, measured_column).predict(
                measured.iloc[[i]])["predicted_corrected"].iloc[0]
        report["after_correction_leave_one_out"] = _agreement(y, held)
        before = report["before_correction"]["mean_absolute_error"]
        after = report["after_correction_leave_one_out"]["mean_absolute_error"]
        report["correction_helps"] = bool(after < before)
        report["verdict"] = (f"Correction reduces the mean absolute error from {before:.2f} to {after:.2f}."
                             if after < before else
                             f"Correction does NOT help (error {before:.2f} -> {after:.2f}). "
                             "Use the uncorrected model or measure more cells.")
    else:
        report["verdict"] = "Fewer than three measured cells: agreement cannot be tested yet."

    correction = Correction(surrogate).fit(measured, measured_column)
    report["correction_type"] = "gaussian process" if correction.gp is not None else "constant offset"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    correction.save(out_dir / "correction.joblib")
    table = pd.concat([measured, correction.predict(measured)], axis=1)
    table.to_csv(out_dir / "measured_vs_predicted.csv", index=False, float_format="%.5g")
    (out_dir / "assessment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def suggest(correction_path: str | Path, candidates_csv: str | Path, out_csv: str | Path,
            n: int = 5, strategy: str = "balanced", kappa: float = 1.5) -> pd.DataFrame:
    """Rank candidate designs for the next fabrication round.

    strategy ``best``     : highest corrected prediction;
             ``explore``  : highest uncertainty (teaches the model the most);
             ``balanced`` : prediction + kappa * uncertainty.
    """
    correction = Correction.load(correction_path)
    candidates = pd.read_csv(candidates_csv)
    scored = pd.concat([candidates, correction.predict(candidates)], axis=1)
    if strategy == "best":
        scored["score"] = scored["predicted_corrected"]
    elif strategy == "explore":
        scored["score"] = scored["uncertainty"]
    elif strategy == "balanced":
        scored["score"] = scored["predicted_corrected"] + kappa * scored["uncertainty"]
    else:
        raise ValueError("strategy must be 'best', 'explore' or 'balanced'")
    top = scored.sort_values("score", ascending=False).head(n).reset_index(drop=True)
    top.insert(0, "rank", range(1, len(top) + 1))
    top.to_csv(out_csv, index=False, float_format="%.5g")
    return top
