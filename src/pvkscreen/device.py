"""Tool 1: reduced-order physics model of a thin-film perovskite solar cell.

The model turns a cell design (materials, thicknesses, defect densities,
resistances, temperature) into a current-voltage curve and the four usual
figures of merit: open-circuit voltage, short-circuit current density, fill
factor and power conversion efficiency.

It is a lumped (zero-dimensional) model built from textbook relations:

* optical generation from a spectrum and a band-edge absorption law,
* carrier collection limited by the diffusion length,
* a radiative recombination current from detailed balance,
* a diffusion current and an interface recombination current (ideality 1),
* a Shockley-Read-Hall current in the depleted absorber (ideality 2),
* series and shunt resistance, including the transport layers.

It runs in milliseconds, which is what makes large design sweeps possible.
It is NOT a drift-diffusion solver and does not replace SCAPS-1D or wxAMPS:
it has no band diagram, no band offsets and no position-dependent fields.
See docs/01_device_model.md for the equations and the limits.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

Q = 1.602176634e-19  # C
KB = 1.380649e-23  # J/K
H = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8  # m/s
T_SUN = 5778.0  # K, effective solar surface temperature


@dataclass
class Design:
    """One cell design. Lengths in nm, densities in cm^-3 or cm^-2."""

    material: str = "absorber"
    # absorber
    band_gap_eV: float = 1.30
    thickness_nm: float = 500.0
    absorption_coeff_cm: float = 1.0e5  # prefactor of the band-edge law
    defect_density_cm3: float = 1.0e14
    capture_cross_section_cm2: float = 1.0e-15
    thermal_velocity_cm_s: float = 1.0e7
    mobility_cm2_Vs: float = 10.0
    doping_cm3: float = 1.0e16
    dos_cb_cm3: float = 2.0e18
    dos_vb_cm3: float = 2.0e18
    band_gap_temp_coeff_eV_K: float = 0.0
    # absorber / transport-layer interface
    interface_defect_density_cm2: float = 1.0e10
    interface_cross_section_cm2: float = 1.0e-15
    # front (window / electron transport) layer
    etl_band_gap_eV: float = 3.5
    etl_thickness_nm: float = 50.0
    etl_mobility_cm2_Vs: float = 1.0
    etl_doping_cm3: float = 1.0e18
    # back (hole transport) layer
    htl_thickness_nm: float = 50.0
    htl_mobility_cm2_Vs: float = 1.0e-2
    htl_doping_cm3: float = 1.0e18
    # contacts and optics
    series_resistance_ohm_cm2: float = 1.0
    shunt_resistance_ohm_cm2: float = 1.0e4
    back_reflector: bool = True
    # operating point
    temperature_K: float = 300.0
    irradiance_W_m2: float = 1000.0

    @classmethod
    def from_dict(cls, data: dict) -> "Design":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown design field(s): {', '.join(unknown)}")
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> "Design":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        positive = [f.name for f in fields(self) if f.name not in
                    ("material", "back_reflector", "band_gap_temp_coeff_eV_K")]
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if not 0.3 <= self.band_gap_eV <= 4.0:
            raise ValueError("band_gap_eV must be between 0.3 and 4.0")


NUMERIC_FIELDS = [f.name for f in fields(Design) if f.type == "float"]


@dataclass
class Spectrum:
    """Photon flux per unit photon energy (photons m^-2 s^-1 eV^-1)."""

    energy_eV: np.ndarray
    flux: np.ndarray
    label: str = "blackbody-5778K"

    @classmethod
    def blackbody(cls, irradiance_W_m2: float = 1000.0, n: int = 1500) -> "Spectrum":
        """A 5778 K blackbody scaled to the requested irradiance.

        This is an approximation of sunlight. It has no atmospheric absorption
        bands, so currents differ by a few percent from the AM1.5G standard.
        Use ``Spectrum.from_csv`` with a tabulated spectrum for reported results.
        """
        e = np.linspace(0.31, 4.5, n)
        x = e * Q / (KB * T_SUN)
        shape = e**2 / np.expm1(x)
        power = np.trapezoid(shape * e * Q, e)  # W m^-2 for unit scale
        return cls(e, shape * irradiance_W_m2 / power)

    @classmethod
    def from_csv(cls, path: str | Path, irradiance_W_m2: float | None = None) -> "Spectrum":
        """Read ``wavelength_nm, irradiance_W_m2_nm`` (for example ASTM G173)."""
        data = np.genfromtxt(path, delimiter=",", names=True)
        wl = np.asarray(data["wavelength_nm"], float)
        irr = np.asarray(data["irradiance_W_m2_nm"], float)
        order = np.argsort(wl)
        wl, irr = wl[order], irr[order]
        e = H * C_LIGHT / (wl * 1e-9) / Q  # eV, decreasing
        # photons per m2 s nm -> per eV: |d lambda / dE| = lambda / E
        flux = irr / (e * Q) * (wl / e)
        e, flux = e[::-1], flux[::-1]
        if irradiance_W_m2 is not None:
            flux = flux * irradiance_W_m2 / np.trapezoid(flux * e * Q, e)
        return cls(e, flux, label=Path(path).name)

    def scaled(self, irradiance_W_m2: float) -> "Spectrum":
        power = np.trapezoid(self.flux * self.energy_eV * Q, self.energy_eV)
        return Spectrum(self.energy_eV, self.flux * irradiance_W_m2 / power, self.label)


@dataclass
class Result:
    voc_V: float
    jsc_mA_cm2: float
    ff_pct: float
    pce_pct: float
    vmpp_V: float
    jmpp_mA_cm2: float
    j_generation_mA_cm2: float
    collection_efficiency: float
    diffusion_length_nm: float
    lifetime_ns: float
    j0_radiative_A_cm2: float
    j0_diffusion_A_cm2: float
    j0_interface_A_cm2: float
    j0_srh_A_cm2: float
    series_resistance_total_ohm_cm2: float

    def to_dict(self) -> dict:
        return asdict(self)


def _band_edge_absorption(energy_eV: np.ndarray, gap_eV: float, alpha0_cm: float) -> np.ndarray:
    """Direct-gap band-edge law, alpha = alpha0 * sqrt((E - Eg) / Eg), in cm^-1."""
    return alpha0_cm * np.sqrt(np.clip(energy_eV - gap_eV, 0.0, None) / gap_eV)


def _layer_resistance(thickness_nm: float, mobility: float, doping: float) -> float:
    """Area resistance of a doped layer, t / (q mu N), in ohm cm^2."""
    return thickness_nm * 1e-7 / (Q * mobility * doping)


def components(design: Design, spectrum: Spectrum | None = None) -> dict:
    """Photocurrent, saturation currents and resistances of a design (A/cm^2)."""
    design.validate()
    d = design
    T = d.temperature_K
    kT = KB * T  # J
    vt = kT / Q  # V
    gap = d.band_gap_eV + d.band_gap_temp_coeff_eV_K * (T - 300.0)
    spectrum = (spectrum or Spectrum.blackbody()).scaled(d.irradiance_W_m2)
    e = spectrum.energy_eV

    thickness_cm = d.thickness_nm * 1e-7
    passes = 2.0 if d.back_reflector else 1.0
    alpha = _band_edge_absorption(e, gap, d.absorption_coeff_cm)
    absorptance = 1.0 - np.exp(-passes * alpha * thickness_cm)
    window = np.exp(-_band_edge_absorption(e, d.etl_band_gap_eV, 1.0e5) * d.etl_thickness_nm * 1e-7)

    # generation: photons absorbed in the absorber, A/cm^2
    j_gen = float(Q * np.trapezoid(window * absorptance * spectrum.flux, e) * 1e-4)

    # collection: Shockley-Read-Hall lifetime -> diffusion length
    lifetime = 1.0 / (d.capture_cross_section_cm2 * d.thermal_velocity_cm_s * d.defect_density_cm3)
    diffusivity = d.mobility_cm2_Vs * vt  # cm^2/s
    diff_len = math.sqrt(diffusivity * lifetime)  # cm
    ratio = thickness_cm / diff_len
    collection = math.tanh(ratio) / ratio if ratio > 1e-9 else 1.0
    j_ph = j_gen * collection

    # radiative limit: emission of a body with this absorptance at temperature T
    e_j = e * Q
    emission = 2.0 * math.pi * e_j**2 / (H**3 * C_LIGHT**2) / np.expm1(e_j / kT)
    j0_rad = float(Q * np.trapezoid(absorptance * emission, e_j) * 1e-4)

    # intrinsic carrier density, with the T^3 scaling of Nc * Nv
    ni_sq = d.dos_cb_cm3 * d.dos_vb_cm3 * (T / 300.0) ** 3 * math.exp(-gap * Q / kT)
    ni = math.sqrt(ni_sq)

    j0_diff = Q * ni_sq * diffusivity / (d.doping_cm3 * diff_len) * math.tanh(ratio)
    surf_velocity = d.interface_cross_section_cm2 * d.thermal_velocity_cm_s * d.interface_defect_density_cm2
    j0_if = Q * surf_velocity * ni_sq / d.doping_cm3
    j0_srh = Q * ni * thickness_cm / (2.0 * lifetime)

    r_series = (d.series_resistance_ohm_cm2
                + _layer_resistance(d.etl_thickness_nm, d.etl_mobility_cm2_Vs, d.etl_doping_cm3)
                + _layer_resistance(d.htl_thickness_nm, d.htl_mobility_cm2_Vs, d.htl_doping_cm3))
    return dict(vt=vt, j_gen=j_gen, j_ph=j_ph, collection=collection, diff_len_cm=diff_len,
                lifetime_s=lifetime, j0_rad=j0_rad, j0_diff=j0_diff, j0_if=j0_if, j0_srh=j0_srh,
                r_series=r_series, r_shunt=d.shunt_resistance_ohm_cm2,
                p_in=d.irradiance_W_m2 * 1e-4)


def _current(vj: np.ndarray | float, c: dict):
    """Terminal current density (A/cm^2) at junction voltage vj."""
    j01 = c["j0_rad"] + c["j0_diff"] + c["j0_if"]
    return (c["j_ph"] - j01 * np.expm1(vj / c["vt"])
            - c["j0_srh"] * np.expm1(vj / (2.0 * c["vt"])) - vj / c["r_shunt"])


def jv_curve(design: Design, spectrum: Spectrum | None = None, points: int = 400):
    """Return terminal voltage (V) and current density (mA/cm^2) arrays."""
    c = components(design, spectrum)
    voc = _voc(c)
    vj = np.linspace(min(0.0, -c["j_ph"] * c["r_series"]) - 0.05, voc, points)
    j = _current(vj, c)
    return vj - j * c["r_series"], j * 1e3


def _voc(c: dict) -> float:
    if c["j_ph"] <= 0:
        return 0.0
    upper = 0.1
    while _current(upper, c) > 0 and upper < 5.0:
        upper += 0.1
    return float(brentq(_current, 0.0, upper, args=(c,), xtol=1e-9))


def simulate(design: Design, spectrum: Spectrum | None = None) -> Result:
    """Compute the figures of merit of one design."""
    c = components(design, spectrum)
    voc = _voc(c)
    rs = c["r_series"]
    # short circuit: terminal voltage zero means vj = j * rs
    if voc > 0:
        vj_sc = brentq(lambda v: v - _current(v, c) * rs, -1.0, voc, xtol=1e-10)
        jsc = float(_current(vj_sc, c))
        vj = np.linspace(vj_sc, voc, 2000)
        j = _current(vj, c)
        v = vj - j * rs
        p = v * j
        i = int(np.argmax(p))
        pmax, vm, jm = float(p[i]), float(v[i]), float(j[i])
    else:
        jsc = pmax = vm = jm = 0.0
    ff = pmax / (voc * jsc) if voc > 0 and jsc > 0 else 0.0
    return Result(
        voc_V=voc, jsc_mA_cm2=jsc * 1e3, ff_pct=ff * 100.0, pce_pct=pmax / c["p_in"] * 100.0,
        vmpp_V=vm, jmpp_mA_cm2=jm * 1e3, j_generation_mA_cm2=c["j_gen"] * 1e3,
        collection_efficiency=c["collection"], diffusion_length_nm=c["diff_len_cm"] * 1e7,
        lifetime_ns=c["lifetime_s"] * 1e9, j0_radiative_A_cm2=c["j0_rad"],
        j0_diffusion_A_cm2=c["j0_diff"], j0_interface_A_cm2=c["j0_if"], j0_srh_A_cm2=c["j0_srh"],
        series_resistance_total_ohm_cm2=rs)


def sweep(design: Design, parameter: str, values, spectrum: Spectrum | None = None) -> list[dict]:
    """Vary one parameter and return one row per value."""
    if parameter not in NUMERIC_FIELDS:
        raise ValueError(f"cannot sweep {parameter!r}; choose one of {NUMERIC_FIELDS}")
    rows = []
    for value in values:
        d = Design.from_dict({**asdict(design), parameter: float(value)})
        r = simulate(d, spectrum)
        rows.append({parameter: float(value), "voc_V": r.voc_V, "jsc_mA_cm2": r.jsc_mA_cm2,
                     "ff_pct": r.ff_pct, "pce_pct": r.pce_pct})
    return rows
