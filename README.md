# pvkscreen

Five command-line tools for screening perovskite solar cell designs before any of them are fabricated.

A physics-based numerical model calculates the output of a given cell design. A machine-learning model trained on many such calculations then predicts the output of designs that were never calculated and ranks the design choices by how much they matter. The remaining tools check those predictions against measured cells and against real operating temperatures.

| # | Tool | What it does | Stage of the work it serves |
|---|---|---|---|
| 1 | `pvkscreen device` | Calculates voltage, current, fill factor and efficiency of one cell design, or sweeps one parameter | Foundation |
| 2 | `pvkscreen dataset` | Builds one design dataset for several materials under one set of conventions, with a record of how it was made | Stage 1 |
| 3 | `pvkscreen surrogate` | Trains and tests a machine-learning model on the dataset, including on a material it has not seen, and ranks the inputs | Stage 1 |
| 4 | `pvkscreen calibrate` | Compares predictions with measured cells, learns the gap, and proposes which cells to fabricate next | Stage 2 |
| 5 | `pvkscreen thermal` | Estimates panel temperature from weather and adds up a year of energy, so designs are compared in a climate | Stage 3 |

Each tool has its own page in [`docs/`](docs).

## Status and limits

Read this before using any number from the tools.

- **The device model is a reduced-order model.** It is built from textbook relations and runs in milliseconds, which is what allows thousands of designs to be swept. It has no band diagram and no band offsets. It does not replace a drift-diffusion solver such as SCAPS-1D or wxAMPS, and it does not reproduce results published with them. See [`docs/01_device_model.md`](docs/01_device_model.md).
- **Nothing here has been validated against fabricated cells.** Tool 4 exists to do that once measurements are available.
- **The example data are synthetic.** The "measured cells", the "CFD results" and the weather files under `examples/inputs/` whose names start with `synthetic_` are generated stand-ins so that the tools can be run end to end. They are not measurements, not simulations of a real panel, and not weather records.
- **The example materials are placeholders.** `absorber_A` to `absorber_E` differ only in band gap and mobility. Replace them with real input values before drawing a conclusion about any real material.
- The default spectrum is a 5778 K blackbody scaled to 1000 W/m². Supply a tabulated AM1.5G file with `--spectrum` for reported results.

## Install

Python 3.10 or newer.

```
pip install -e .[dev]
pytest
```

## Quick start

```
python examples/run_all.py
```

runs every tool once and writes the outputs under `examples/`. The individual commands:

```
# Tool 1: one design, then a sweep of defect density
pvkscreen device --design examples/inputs/design_mid_gap.json --out jv_curve.csv
pvkscreen device --design examples/inputs/design_mid_gap.json --sweep defect_density_cm3 1e12 1e18 7 --log

# Tool 2: one dataset, five materials, one set of conventions
pvkscreen dataset generate --space examples/inputs/space.json --out stage1_dataset --n 400
pvkscreen dataset validate --csv stage1_dataset/dataset.csv

# Tool 3: train, test and rank the inputs
pvkscreen surrogate train --dataset stage1_dataset/dataset.csv --out model

# Tool 4: compare with measured cells, then choose the next ones
pvkscreen calibrate assess --model model/model.joblib --measured cells.csv --out calibration
pvkscreen calibrate suggest --correction calibration/correction.joblib --candidates candidates.csv --out next_cells.csv

# Tool 5: yearly energy of several designs in one climate
pvkscreen thermal yield --design a.json b.json c.json --weather weather.csv --out yield
```

## What the example run shows

These numbers come from `examples/run_all.py` on the placeholder materials and synthetic stand-in data. They show that the tools work. They say nothing about any real cell.

**Tool 3, model comparison on 2,000 simulated designs** (`examples/tool3_model/report.md`):

| Model | Test R² | 5-fold R² | R² on a material left out of training |
|---|---|---|---|
| Random Forest | 0.971 | 0.975 | 0.889 |
| Gradient-boosted trees | 0.982 | 0.986 | 0.900 |
| Neural network | 0.990 | 0.991 | 0.955 |

Every model does worse on a material it was not trained on. That gap is the reason the left-out-material test is reported next to the ordinary test split.

**Tool 4, synthetic "measured" cells** (`examples/tool4_calibration/assessment.json`): the uncorrected model ranks the 14 cells almost correctly (Spearman 0.96) but overstates efficiency by 7.3 points on average. The learned correction brings the error to 1.2 points in a leave-one-out test.

**Tool 5, synthetic clear-sky years** (`examples/tool5_thermal/`): the same design loses about 3.1% of its yearly energy to heating in the hot example and about 0.7% in the cold one. For the temperature model learned from the CFD stand-in, a two-coefficient heat-balance form fitted to the data (error 0.6 °C) beat a Random Forest (3.8 °C), and the tool kept the better one.

## Related publications

The machine-learning steps in tool 3 follow the practice used in these studies: a Random Forest, an 80/20 split, five-fold cross-validation and a ranking of inputs by importance. Their device results were computed with SCAPS-1D, not with the model in this repository.

- A. I. Shimul et al., "Numerical insights into CsSnBr3 perovskite solar cells: Evaluating organic charge transport layers using DFT, SCAPS-1D, and wxAMPS simulations," *Optics Communications* 579, 131558 (2025).
- A. Ghosh et al., "Machine Learning-Driven SCAPS Modeling for Optimizing CH3NH3SnBr3 Perovskite Solar Cells: Analytical Insights into Materials for Hole Transport and the Active Layer," *Langmuir* 41(17), 11215–11237 (2025). doi:10.1021/acs.langmuir.5c01125
- M. S. Reza et al., "Enhancing RbSnBr3 perovskite solar cells performances: machine learning-driven optimization of active layers and electron transport materials using SCAPS-1D," *European Physical Journal Plus* 140, 990 (2025). doi:10.1140/epjp/s13360-025-06937-2
- M. S. Reza et al., "Studies of using RbPbBr3 and AgCdF3 as double absorber layer in solar cell to enhance the efficiency up to 31%," *Optics Communications* 586, 131880 (2025).

## How this code was written

This code was written with the help of an AI coding assistant. The maintainer is responsible for reviewing it, testing it and deciding what it is used for.

## Licence

MIT. See [`LICENSE`](LICENSE).
