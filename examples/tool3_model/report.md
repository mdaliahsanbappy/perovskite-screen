# Model report: predicting `pce_pct`

Dataset: `dataset.csv` (2000 designs). Inputs: 8.

The dataset is simulated. These scores say how well the model reproduces the simulator,
not how well it predicts fabricated cells.

| Model | Test R2 | Test MAE | 5-fold R2 | Left-out-material R2 | Left-out-material MAE |
|---|---|---|---|---|---|
| random forest | 0.971 | 0.796 | 0.975 | 0.889 | 1.722 |
| gradient boosting | 0.982 | 0.652 | 0.986 | 0.900 | 1.621 |
| neural network | 0.990 | 0.448 | 0.991 | 0.955 | 0.994 |

## Which inputs matter most (Random Forest, permutation importance)

| Rank | Input | Drop in R2 when shuffled |
|---|---|---|
| 1 | `defect_density_cm3` | 1.7092 |
| 2 | `thickness_nm` | 0.1791 |
| 3 | `interface_defect_density_cm2` | 0.0757 |
| 4 | `doping_cm3` | 0.0423 |
| 5 | `mobility_cm2_Vs` | 0.0284 |
| 6 | `band_gap_eV` | 0.0238 |
| 7 | `series_resistance_ohm_cm2` | 0.0220 |
| 8 | `htl_mobility_cm2_Vs` | 0.0000 |

Uncertainty check (spread vs. actual error, Spearman): 0.27
