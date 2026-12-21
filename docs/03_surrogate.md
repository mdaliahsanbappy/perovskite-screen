# Tool 3: machine-learning model

`pvkscreen surrogate` trains a model that predicts a cell's output from its design, tests it, and ranks the inputs.

## Use

```
pvkscreen surrogate train   --dataset stage1_dataset/dataset.csv --out model --target pce_pct
pvkscreen surrogate predict --model model/model.joblib --designs new_designs.csv --out predictions.csv
```

## What `train` does

1. Takes every design column that varies as an input. Columns spanning more than two decades are used on a log scale.
2. Fits three model types: a Random Forest, gradient-boosted trees and a small neural network.
3. Tests each one three ways:
   - a held-out 20% test split;
   - five-fold cross-validation;
   - **leave-one-material-out**: train on all materials but one and predict the one left out. This is the test that matters when the model is asked about a new material. It needs at least three materials.
4. Ranks the inputs by permutation importance: how much the test score drops when one input is shuffled.
5. Checks whether the forest's own spread tracks its actual error.
6. Saves the Random Forest refitted on all rows (`model.joblib`), `report.json`, `report.md` and `parity_test_split.csv`.

## What `predict` returns

For each design: the prediction, the spread across the forest's trees, and a flag when any input lies outside the range the model was trained on. Treat flagged predictions as extrapolation.

## Reading the scores

The dataset is simulated, so the scores say how well the model reproduces the simulator. They do not say how well it predicts fabricated cells. That is tool 4's job.
