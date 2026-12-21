# Tool 4: calibration against measured cells

`pvkscreen calibrate` compares the model with fabricated cells, learns the difference, and proposes what to fabricate next.

## Use

```
pvkscreen calibrate assess  --model model/model.joblib --measured cells.csv --out calibration
pvkscreen calibrate suggest --correction calibration/correction.joblib --candidates candidates.csv \
                            --out next_cells.csv --n 5 --strategy balanced
```

The measured table has the same design columns as the dataset plus `pce_measured_pct` (change the name with `--column`).

## What `assess` reports

- **Before correction:** mean absolute error, mean bias, and two rank correlations (Spearman and Kendall). For screening, rank agreement matters more than absolute error: a model that is 7 points too high but orders the designs correctly still picks the right ones.
- **After correction:** the same measures, computed by leave-one-out. Each cell is predicted from a correction fitted to all the others, so the improvement is not flattered by fitting and testing on the same cells.
- **A verdict:** whether the correction reduces the error. If it does not, the tool says so.

## The correction

The difference between measured and predicted efficiency is modelled as a Gaussian process over the design parameters. With fewer than five cells only a constant offset is fitted. Each corrected prediction carries an uncertainty combining the forest's spread and the Gaussian process's own.

## What `suggest` does

It scores candidate designs for the next fabrication round:

- `best`: highest corrected prediction;
- `explore`: highest uncertainty, the cell that would teach the model the most;
- `balanced`: prediction plus `kappa` times uncertainty.

## Limits

A correction fitted to a dozen cells is a rough one. It interpolates among the measured designs and should not be trusted far from them; the uncertainty column shows where that is.
