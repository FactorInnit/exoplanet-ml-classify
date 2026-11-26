"""Load the Kepler DR25 TCE table and attach KOI labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Columns used by the November 2025 notebook. The TCE file stores the same
# 26 fields that were downloaded from the Q1–Q17 DR25 delivery.
TCE_FILE = "q1_q17_dr25_tce.csv"
KOI_FILE = "cumulative_koi.csv"

KOI_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_score",
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_srad",
]

FEATURE_COLUMNS = [
    "tce_period",
    "tce_duration",
    "tce_depth",
    "tce_impact",
    "tce_model_snr",
    "tce_sradius",
    "Rp_est",
]

# CONFIRMED and CANDIDATE are the positive class. FALSE POSITIVE is the negative class.
LABEL_MAP = {"CONFIRMED": 1, "CANDIDATE": 1, "FALSE POSITIVE": 0}

# One solar radius expressed in Earth radii, as used when estimating Rp from depth.
SOLAR_RADIUS_EARTH = 109.2
# Estimated radii above this are treated as missing. They come from bad depths or giant stellar radii.
RADIUS_CAP_EARTH = 100.0


def load_csv(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", engine="python")


def load_catalogs(data_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    tce = load_csv(data_dir / TCE_FILE)
    koi = load_csv(data_dir / KOI_FILE)
    missing = [column for column in KOI_COLUMNS if column not in koi.columns]
    if missing:
        raise ValueError(f"KOI table is missing {missing}")
    return tce, koi[KOI_COLUMNS].copy()


def join_on_kepid(tce: pd.DataFrame, koi: pd.DataFrame) -> pd.DataFrame:
    """Left-join every TCE to every KOI of the same Kepler ID.

    A star with several KOIs contributes several rows for each of its TCEs.
    That is the join used in the original notebook. It is not a period match:
    a TCE can inherit a KOI whose period belongs to a different signal.
    """
    return tce.merge(koi, on="kepid", how="left")


def add_radius_feature(frame: pd.DataFrame) -> pd.DataFrame:
    """Estimate planet radius in Earth radii from transit depth and stellar radius.

    Depth is stored in parts per million. Rp/Rs = sqrt(depth), and
    Rp = (Rp/Rs) * R_star * 109.2.
    """
    out = frame.copy()
    depth_fraction = pd.to_numeric(out["tce_depth"], errors="coerce") / 1e6
    stellar_radius = pd.to_numeric(out["tce_sradius"], errors="coerce")
    out["depth_frac"] = depth_fraction
    radius = np.sqrt(depth_fraction) * stellar_radius * SOLAR_RADIUS_EARTH
    radius = radius.where(radius <= RADIUS_CAP_EARTH)
    out["Rp_est"] = radius
    return out


def add_label(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["label"] = out["koi_disposition"].map(LABEL_MAP)
    return out


def labeled_sample(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with a disposition and a complete feature vector."""
    required = FEATURE_COLUMNS + ["label"]
    return frame.dropna(subset=required).copy()


def match_koi_by_period(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each TCE, the KOI whose orbital period is closest.

    Rows with no KOI period are dropped. ``period_rel_err`` is
    |P_tce - P_koi| / |P_koi|.
    """
    matched = frame.dropna(subset=["koi_period"]).copy()
    koi_period = pd.to_numeric(matched["koi_period"], errors="coerce").abs().replace(0, np.nan)
    tce_period = pd.to_numeric(matched["tce_period"], errors="coerce")
    matched["period_rel_err"] = (tce_period - koi_period).abs() / koi_period
    matched = matched.sort_values("period_rel_err", kind="mergesort")
    return matched.groupby(["kepid", "tce_plnt_num"], as_index=False).head(1).copy()
