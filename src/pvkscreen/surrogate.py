"""Tool 3: train and test a machine-learning model on a design dataset.

The model learns to predict a cell's output from its design parameters so that
new designs can be ranked without running the simulator. Three model types are
compared: Random Forest, gradient-boosted trees and a small neural network.

Each model is tested three ways:

* a held-out 20% test split,
* five-fold cross-validation,
* leave-one-material-out: train on all materials but one and predict the one
  left out. This is the test that matters for a new material.

The report also ranks the inputs by permutation importance, and the saved
model returns an uncertainty with every prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import OUTPUT_COLUMNS, __version__
from .device import NUMERIC_FIELDS

LOG_SPAN = 100.0  # a feature spanning more than this ratio is used on a log scale


def select_features(data: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Design columns that vary, and which of them to take the log of."""
    features = [c for c in data.columns if c in NUMERIC_FIELDS and data[c].nunique() > 1]
    if not features:
        raise ValueError("no varying design columns found in the dataset")
    logged = [c for c in features if data[c].min() > 0 and data[c].max() / data[c].min() > LOG_SPAN]
    return features, logged


def build_matrix(data: pd.DataFrame, features: list[str], logged: list[str]) -> np.ndarray:
    frame = data[features].astype(float).copy()
    for column in logged:
        frame[column] = np.log10(frame[column])
    return frame.to_numpy()


def make_models(seed: int = 0) -> dict:
    return {
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                                       random_state=seed),
        "neural_network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=2000,
                                                                       early_stopping=True, random_state=seed)),
    }


def _scores(y_true, y_pred) -> dict:
    return {"r2": float(r2_score(y_true, y_pred)), "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(root_mean_squared_error(y_true, y_pred))}


class Surrogate:
    """A fitted Random Forest with its feature recipe, saved as one file."""

    def __init__(self, model, features, logged, target, training_range):
        self.model, self.features, self.logged, self.target = model, features, logged, target
        self.training_range = training_range
        self.version = __version__

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prediction, spread across the trees, and an out-of-range flag."""
        missing = [c for c in self.features if c not in data]
        if missing:
            raise ValueError(f"designs are missing column(s): {', '.join(missing)}")
        x = build_matrix(data, self.features, self.logged)
        per_tree = np.stack([tree.predict(x) for tree in self.model.estimators_])
        outside = np.zeros(len(data), dtype=bool)
        for column, (low, high) in self.training_range.items():
            outside |= (data[column].to_numpy() < low) | (data[column].to_numpy() > high)
        return pd.DataFrame({f"{self.target}_predicted": per_tree.mean(axis=0),
                             f"{self.target}_std": per_tree.std(axis=0),
                             "outside_training_range": outside}, index=data.index)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Surrogate":
        return joblib.load(path)


def train(dataset_csv: str | Path, out_dir: str | Path, target: str = "pce_pct", seed: int = 0) -> dict:
    """Compare the three model types, save the Random Forest and a report."""
    data = pd.read_csv(dataset_csv)
    if target not in data:
        raise ValueError(f"target column {target!r} not in dataset (have {OUTPUT_COLUMNS})")
    data = data.dropna(subset=[target]).reset_index(drop=True)
    features, logged = select_features(data)
    x, y = build_matrix(data, features, logged), data[target].to_numpy(float)
    groups = data["material"].astype(str).to_numpy() if "material" in data else None

    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=seed)
    report = {"generator": f"pvkscreen surrogate train {__version__}", "dataset": Path(dataset_csv).name,
              "rows": int(len(data)), "target": target, "features": features, "log_scaled": logged,
              "split": "80% train / 20% test, 5-fold cross-validation, leave-one-material-out",
              "models": {}}
    fitted = {}
    for name, model in make_models(seed).items():
        model.fit(x_tr, y_tr)
        fitted[name] = model
        entry = {"test_split": _scores(y_te, model.predict(x_te))}
        cv = cross_val_predict(make_models(seed)[name], x, y, cv=KFold(5, shuffle=True, random_state=seed))
        entry["cross_validation_5fold"] = _scores(y, cv)
        if groups is not None and len(set(groups)) >= 3:
            held = cross_val_predict(make_models(seed)[name], x, y, groups=groups, cv=LeaveOneGroupOut())
            entry["leave_one_material_out"] = {
                "overall": _scores(y, held),
                "by_material": {g: _scores(y[groups == g], held[groups == g]) for g in sorted(set(groups))}}
        report["models"][name] = entry

    forest = fitted["random_forest"]
    importance = permutation_importance(forest, x_te, y_te, n_repeats=10, random_state=seed)
    ranked = sorted(zip(features, importance.importances_mean, importance.importances_std), key=lambda t: -t[1])
    report["feature_importance"] = [{"feature": f, "mean_drop_in_r2": float(m), "std": float(s)} for f, m, s in ranked]

    per_tree = np.stack([tree.predict(x_te) for tree in forest.estimators_])
    spread, error = per_tree.std(axis=0), np.abs(per_tree.mean(axis=0) - y_te)
    report["uncertainty_check"] = {
        "note": "correlation between the forest's own spread and its actual error on the test split",
        "spearman": float(pd.Series(spread).corr(pd.Series(error), method="spearman"))}

    final = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1).fit(x, y)
    ranges = {c: (float(data[c].min()), float(data[c].max())) for c in features}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Surrogate(final, features, logged, target, ranges).save(out_dir / "model.joblib")
    pd.DataFrame({"actual": y_te, "predicted": forest.predict(x_te), "tree_std": spread}).to_csv(
        out_dir / "parity_test_split.csv", index=False, float_format="%.5g")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict) -> str:
    lines = [f"# Model report: predicting `{report['target']}`", "",
             f"Dataset: `{report['dataset']}` ({report['rows']} designs). Inputs: {len(report['features'])}.",
             "", "The dataset is simulated. These scores say how well the model reproduces the simulator,",
             "not how well it predicts fabricated cells.", "",
             "| Model | Test R2 | Test MAE | 5-fold R2 | Left-out-material R2 | Left-out-material MAE |",
             "|---|---|---|---|---|---|"]
    for name, entry in report["models"].items():
        lomo = entry.get("leave_one_material_out", {}).get("overall")
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {} | {} |".format(
            name.replace("_", " "), entry["test_split"]["r2"], entry["test_split"]["mae"],
            entry["cross_validation_5fold"]["r2"],
            f"{lomo['r2']:.3f}" if lomo else "n/a", f"{lomo['mae']:.3f}" if lomo else "n/a"))
    lines += ["", "## Which inputs matter most (Random Forest, permutation importance)", "",
              "| Rank | Input | Drop in R2 when shuffled |", "|---|---|---|"]
    for rank, row in enumerate(report["feature_importance"], 1):
        lines.append(f"| {rank} | `{row['feature']}` | {row['mean_drop_in_r2']:.4f} |")
    lines += ["", f"Uncertainty check (spread vs. actual error, Spearman): "
              f"{report['uncertainty_check']['spearman']:.2f}", ""]
    return "\n".join(lines)


def predict(model_path: str | Path, designs_csv: str | Path, out_csv: str | Path) -> pd.DataFrame:
    """Apply a saved model to a table of designs."""
    designs = pd.read_csv(designs_csv)
    result = pd.concat([designs, Surrogate.load(model_path).predict(designs)], axis=1)
    result.to_csv(out_csv, index=False, float_format="%.6g")
    return result
