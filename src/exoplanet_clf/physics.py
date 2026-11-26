"""Transit geometry, an estimated signal-to-noise ratio, and follow-up flags.

The calculations follow the physics cells of the original notebook. They use
catalog TCE parameters. They do not re-run a Box Least Squares search or a
wavelet decomposition on the pixel light curves.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pandas as pd

R_SUN_M = 6.957e8
R_EARTH_M = 6.371e6
M_SUN_KG = 1.98847e30
G_SI = 6.67430e-11
AU_M = 1.496e11
# Photometric noise used when the catalog has no CDPP column, in fractional flux.
SIGMA_PHOT_DEFAULT = 100e-6
# Baseline assumed when converting a single-transit depth into a mission SNR.
MISSION_DAYS = 4.0 * 365.25
CADENCE_SEC = 30 * 60.0
R_SUN_AU = 0.00465047
BOND_ALBEDO = 0.3


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def radius_class(radius_earth: float) -> str:
    if pd.isna(radius_earth):
        return "Unknown"
    if radius_earth < 1.25:
        return "Earth-size"
    if radius_earth < 2.0:
        return "Super-Earth"
    if radius_earth < 4.0:
        return "Mini-Neptune"
    if radius_earth < 6.0:
        return "Neptune-like"
    if radius_earth < 15.0:
        return "Gas giant"
    return "Stellar/brown-dwarf"


def add_physics(frame: pd.DataFrame) -> pd.DataFrame:
    """Add radius, semi-major axis, expected duration, and an SNR estimate."""
    out = frame.copy()
    depth_ppm = _numeric(out, "tce_depth")
    depth_frac = depth_ppm / 1e6
    period_days = _numeric(out, "tce_period")
    period_sec = period_days * 86400.0
    duration_raw = _numeric(out, "tce_duration")

    median_duration = np.nanmedian(duration_raw.to_numpy(dtype=float))
    if np.isfinite(median_duration) and median_duration > 200:
        duration_hours = duration_raw / 3600.0
    else:
        duration_hours = duration_raw

    stellar_radius = _numeric(out, "tce_sradius")
    if np.nanmedian(stellar_radius.to_numpy(dtype=float)) > 50:
        stellar_radius = stellar_radius / R_SUN_M
    out["srad_Rsun"] = stellar_radius
    out["smass_Msun"] = out["srad_Rsun"] ** 0.8

    radius_ratio = np.sqrt(depth_frac.where(depth_frac > 0))
    out["Rp_over_Rs"] = radius_ratio
    out["Rp_m"] = radius_ratio * out["srad_Rsun"] * R_SUN_M
    out["Rp_Re"] = out["Rp_m"] / R_EARTH_M

    star_mass_kg = out["smass_Msun"] * M_SUN_KG
    with np.errstate(invalid="ignore", divide="ignore"):
        semi_major_m = ((G_SI * star_mass_kg * (period_sec**2)) / (4.0 * pi**2)) ** (1.0 / 3.0)
    out["a_m"] = semi_major_m
    out["a_AU"] = out["a_m"] / AU_M

    stellar_radius_m = out["srad_Rsun"] * R_SUN_M
    impact = _numeric(out, "tce_impact")
    radius_ratio_filled = out["Rp_over_Rs"].fillna(0)
    cos_i = (impact * stellar_radius_m / out["a_m"]).clip(-0.999999, 0.999999)
    sin_i = np.sqrt(1.0 - cos_i**2)
    chord = np.sqrt(np.maximum((1.0 + radius_ratio_filled) ** 2 - impact**2, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        expected_sec = (period_sec / pi) * (stellar_radius_m / out["a_m"]) * (
            chord / np.where(sin_i == 0, np.nan, sin_i)
        )
    out["T_expected_geom_hours"] = expected_sec / 3600.0
    out["T_obs_hours"] = duration_hours
    out["DeltaT_hours"] = out["T_obs_hours"] - out["T_expected_geom_hours"]
    out["DeltaT_norm"] = out["DeltaT_hours"] / out["T_expected_geom_hours"]

    n_transits = (MISSION_DAYS / period_days).fillna(0).astype(int).clip(lower=1)
    n_points = ((out["T_obs_hours"] * 3600.0) / CADENCE_SEC).fillna(0).astype(int).clip(lower=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["SNR_est"] = (depth_frac / SIGMA_PHOT_DEFAULT) * np.sqrt(n_transits * n_points)
    if "tce_model_snr" in out.columns:
        out["SNR_catalog"] = _numeric(out, "tce_model_snr")

    out["planet_class_radius"] = out["Rp_Re"].map(radius_class)
    if "tce_eqt" in out.columns:
        out["Teq"] = _numeric(out, "tce_eqt")
        out["Teq_phys"] = (
            _numeric(out, "tce_steff")
            * np.sqrt((out["srad_Rsun"] * R_SUN_AU) / (2.0 * out["a_AU"]))
            * (1.0 - BOND_ALBEDO) ** 0.25
        )
    return out


def add_followup_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag signals whose radius, SNR, or duration is hard to reconcile with a planet.

    This is the screen that marked 8,005 of the 37,901 joined rows in the notebook.
    A missing value does not by itself raise a flag: pandas comparisons with NaN are false.
    """
    out = frame.copy()
    out["flag_radius_physics"] = ((out["Rp_Re"] < 0.3) | (out["Rp_Re"] > 30)).astype(int)
    out["flag_snr_physics"] = (out["SNR_est"] < 5).astype(int)
    out["flag_duration_physics"] = (out["DeltaT_norm"].abs() > 3).astype(int)
    out["PHYSICS_FLAG_FINAL"] = (
        out["flag_radius_physics"] | out["flag_snr_physics"] | out["flag_duration_physics"]
    ).astype(int)
    return out
