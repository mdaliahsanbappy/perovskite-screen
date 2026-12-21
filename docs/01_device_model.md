# Tool 1: device model

`pvkscreen device` turns one cell design into a current-voltage curve and four numbers: open-circuit voltage, short-circuit current density, fill factor and efficiency.

## Use

```
pvkscreen device --design design.json --out jv_curve.csv
pvkscreen device --design design.json --sweep thickness_nm 100 1500 15
pvkscreen device --design design.json --sweep defect_density_cm3 1e12 1e18 7 --log
pvkscreen device --design design.json --spectrum am15g.csv
```

A design file is JSON. Any field left out takes its default. The fields are listed in `src/pvkscreen/device.py` (`Design`). The spectrum file has two columns, `wavelength_nm` and `irradiance_W_m2_nm`.

## What the model calculates

All quantities are per unit area.

1. **Generation.** The absorber absorbs a fraction `1 - exp(-p * alpha * d)` of the photons at each energy, where `d` is its thickness, `p` is 2 with a back reflector and 1 without, and `alpha = alpha0 * sqrt((E - Eg) / Eg)` above the band gap `Eg`. The front layer removes photons above its own band gap first.
2. **Collection.** The defect density sets the carrier lifetime, `tau = 1 / (sigma * v_th * N_t)`. With the mobility this gives the diffusion length `L = sqrt(D * tau)`, `D = mu * kT/q`. The collected fraction is `(L/d) * tanh(d/L)`.
3. **Recombination.** Four currents oppose the photocurrent:
   - radiative, from detailed balance: the cell emits as a body with its own absorptance at its own temperature;
   - diffusion, `q * n_i^2 * D / (N * L) * tanh(d/L)`;
   - interface, `q * S * n_i^2 / N` with `S = sigma_if * v_th * N_it`;
   - Shockley-Read-Hall in the depleted absorber, `q * n_i * d / (2 * tau)`, with ideality factor 2.
4. **Resistance.** Contact resistance plus the two transport layers, each `t / (q * mu * N)`, in series; a shunt resistance in parallel.
5. **Temperature** enters through `kT`, the intrinsic carrier density and, optionally, a linear band-gap coefficient.

## Checks built into the tests

- With defects, interface states and resistance switched off, the best efficiency is about 31%, the detailed-balance limit for a 5778 K blackbody sun.
- No design exceeds that limit.
- More defects lower efficiency; interface defects lower voltage; heat lowers voltage and efficiency; current scales with irradiance.

## Limits

- It is a lumped model. It has no band diagram, band offsets, electric field profile or position-dependent generation. Effects that depend on band alignment between layers are outside it.
- The transport layers enter only through their resistance and the front layer's absorption.
- The depleted-absorber term assumes the whole absorber is depleted, which suits thin films and overstates this loss in thick ones.
- The default spectrum is a scaled blackbody, not AM1.5G.
- It has not been compared with fabricated cells or with a drift-diffusion solver. Use it to sweep and rank, and confirm the designs that matter with a full solver.
