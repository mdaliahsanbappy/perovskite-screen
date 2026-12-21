# Tool 2: dataset builder

`pvkscreen dataset` produces one table of designs and results for several materials under one set of conventions, and records how the table was made.

## Use

```
pvkscreen dataset generate --space space.json --out stage1_dataset --n 500 --seed 0
pvkscreen dataset validate --csv stage1_dataset/dataset.csv
pvkscreen dataset import   --csv outside.csv --map columns.json --source "SCAPS-1D 3.3.10" --out outside_mapped.csv
pvkscreen dataset combine  --csv a.csv b.csv --out combined.csv
```

## The design-space file

```
{
  "materials": { "name": { "band_gap_eV": 1.3, "mobility_cm2_Vs": 20 } },
  "ranges":    { "thickness_nm": {"low": 100, "high": 1500},
                 "defect_density_cm3": {"low": 1e12, "high": 1e17, "scale": "log"} },
  "fixed":     { "temperature_K": 300 }
}
```

- `materials`: the properties that differ between absorbers.
- `ranges`: the parameters varied for every material, sampled by Latin hypercube. Use `"scale": "log"` for quantities spanning decades.
- `fixed`: settings held the same for every design.

Because every material is sampled over the same ranges with the same fixed settings, the rows can be compared directly.

## What is written

- `dataset.csv`: one row per design, with the design columns, the four outputs, a `source` column and a `conventions` fingerprint.
- `dataset_card.json`: date, seed, row count, materials, ranges, fixed settings, the fingerprint and the range of each output. The card states that the rows are simulated.

## Bringing in results from another simulator

`import` renames the columns of an outside table with a JSON map such as `{"Absorber": "material", "t (nm)": "thickness_nm", "PCE": "pce_pct"}`, labels every row with the source you give, and checks the result. It reads a plain CSV. It does not read any simulator's native file format.

## What `validate` checks

Outputs inside physical bounds, positive design values, duplicated designs, and rows produced under more than one set of conventions. It exits with status 1 if it finds a problem.
