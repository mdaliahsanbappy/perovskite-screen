# Tool 5: operating temperature and yearly energy

`pvkscreen thermal` compares designs on the energy they deliver over a year in a given climate.

## Use

```
pvkscreen thermal yield   --design a.json b.json --weather weather.csv --out yield --model faiman
pvkscreen thermal fit-cfd --cfd cfd_results.csv --out cfd_model.joblib
pvkscreen thermal yield   --design a.json b.json --weather weather.csv --out yield \
                          --model learned --learned cfd_model.joblib
pvkscreen thermal demo-weather --latitude 30 --mean-temp 21 --seasonal-swing 16 --out demo.csv
```

## Weather input

A CSV with one row per hour and the columns `ghi` (W/m2), `temp_air` (deg C) and `wind_speed` (m/s). The irradiance column is used as the irradiance in the plane of the panel. For a tilted panel, supply plane-of-array irradiance.

## Cell temperature

| Model | Formula | Source of coefficients |
|---|---|---|
| `noct` | `T = T_air + (NOCT - 20) / 800 * G` | nominal operating cell temperature, 45 deg C by default |
| `faiman` | `T = T_air + G / (u0 + u1 * wind)` | Faiman (2008): `u0 = 25.0`, `u1 = 6.84` |
| `sandia` | `T = G * exp(a + b * wind) + T_air + G/1000 * dT` | King et al. (2004), open rack glass/polymer |
| `learned` | fitted to heat-flow simulation results | your own CFD runs |

## Learning the temperature model from CFD

A detailed heat-flow simulation of one afternoon can take thousands of time steps. `fit-cfd` takes a table of finished runs (`irradiance_W_m2`, `air_temp_C`, `wind_speed_m_s`, `cell_temp_C`) and fits two models: the two-coefficient heat-balance form with its coefficients learned from the runs, and a Random Forest. It cross-validates both and keeps the more accurate one. With a few dozen runs the physical form usually wins, because it has two numbers to learn instead of a whole surface.

## Yearly energy

The device model is evaluated on a grid of irradiance and temperature and interpolated for every daylight hour. The report gives, for each design: efficiency at the test condition, energy over the record, energy if the cell had stayed at 25 deg C, the percentage lost to heating, the irradiance-weighted and peak cell temperature, and the design's rank by energy next to its rank by test efficiency.

## Limits

- `demo-weather` writes a synthetic clear-sky year with no clouds. It is for trying the tool. Use a measured or typical-year file for any result you report.
- Spectrum changes through the day, angle-of-incidence losses, soiling and degradation are not modelled.
- The temperature models describe steady state. They ignore the panel's heat capacity.
