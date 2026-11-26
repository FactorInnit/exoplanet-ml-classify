"""Reproduce the notebook and the star-held-out checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from exoplanet_clf.dataset import (
    FEATURE_COLUMNS,
    add_label,
    add_radius_feature,
    join_on_kepid,
    labeled_sample,
    load_catalogs,
    match_koi_by_period,
)
from exoplanet_clf.models import (
    TUNED_FOREST_PARAMS,
    fit_and_score,
    make_forest,
    make_mlp,
    row_split,
    snr_threshold_baseline,
    star_split,
)
from exoplanet_clf.physics import add_followup_flags, add_physics
from exoplanet_clf.plots import save_confusion, save_importances, save_radius_hist, save_roc


def prepare_joined(data_dir: Path | str) -> pd.DataFrame:
    tce, koi = load_catalogs(data_dir)
    joined = join_on_kepid(tce, koi)
    joined = add_label(joined)
    joined = add_radius_feature(joined)
    return joined


def _round_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    rounded = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            rounded[key] = round(value, 6)
        else:
            rounded[key] = value
    return rounded


def _class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["planet_class_radius"].value_counts(dropna=False)
    return {str(name): int(count) for name, count in counts.items()}


def _followup_populations(physics: pd.DataFrame) -> dict[str, Any]:
    """Signals a follow-up list would actually keep.

    A row counts only when the physics screen is clear, the attached KOI is a
    candidate or a confirmed planet, and that KOI's period agrees with the TCE
    to 1%. The period cut drops rows where the kepid join attached a different
    signal's disposition.
    """
    period_error = (physics["tce_period"] - physics["koi_period"]).abs() / physics["koi_period"].abs()
    keep = physics[
        (physics["PHYSICS_FLAG_FINAL"] == 0)
        & (physics["koi_disposition"].isin(["CONFIRMED", "CANDIDATE"]))
        & (period_error < 0.01)
    ].copy()
    keep = keep.sort_values("period_rel_err" if "period_rel_err" in keep.columns else "tce_period")
    # One row per TCE. The kepid join can still duplicate a TCE before this cut.
    keep = keep.drop_duplicates(["kepid", "tce_plnt_num"])
    small = keep[keep["planet_class_radius"].isin(["Earth-size", "Super-Earth", "Mini-Neptune"])]
    return {
        "period_matched_unflagged_planet_like": int(len(keep)),
        "earth_to_mini_neptune": int(len(small)),
        "by_class": _class_counts(keep) if len(keep) else {},
    }


def run(data_dir: Path | str, output_dir: Path | str) -> dict[str, Any]:
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    tce, koi = load_catalogs(data_dir)
    joined = add_radius_feature(add_label(join_on_kepid(tce, koi)))
    labeled = labeled_sample(joined)
    train, test = row_split(labeled, FEATURE_COLUMNS)

    forest, forest_metrics, forest_probability = fit_and_score(
        make_forest(), train, test, FEATURE_COLUMNS
    )
    tuned, tuned_metrics, tuned_probability = fit_and_score(
        make_forest(TUNED_FOREST_PARAMS), train, test, FEATURE_COLUMNS
    )
    _mlp, mlp_metrics, mlp_probability = fit_and_score(
        make_mlp(), train, test, FEATURE_COLUMNS, scale=True
    )
    baseline = snr_threshold_baseline(train, test)

    star_train, star_test = star_split(labeled)
    _star_model, star_metrics, star_probability = fit_and_score(
        make_forest(), star_train, star_test, FEATURE_COLUMNS
    )

    period_matched = labeled_sample(match_koi_by_period(joined))
    period_matched_close = period_matched[period_matched["period_rel_err"] < 0.01]
    close_train, close_test = star_split(period_matched_close)
    _close_model, close_metrics, _close_probability = fit_and_score(
        make_forest(), close_train, close_test, FEATURE_COLUMNS
    )

    physics = add_followup_flags(add_physics(joined))
    # period_rel_err is only defined after the period match; attach it for the population cut
    # by recomputing against the KOI period already present on the joined rows.
    physics["period_rel_err"] = (physics["tce_period"] - physics["koi_period"]).abs() / physics[
        "koi_period"
    ].abs()
    flagged = int(physics["PHYSICS_FLAG_FINAL"].sum())
    populations = _followup_populations(physics)

    importances = {
        name: round(float(value), 6)
        for name, value in zip(FEATURE_COLUMNS, forest.feature_importances_, strict=True)
    }
    summary: dict[str, Any] = {
        "catalog": {
            "tce_rows": int(len(tce)),
            "koi_rows": int(len(koi)),
            "joined_rows": int(len(joined)),
            "labeled_rows": int(len(labeled)),
            "planet_like": int((labeled["label"] == 1).sum()),
            "false_positive": int((labeled["label"] == 0).sum()),
            "unique_stars_in_labeled_sample": int(labeled["kepid"].nunique()),
            "test_rows_whose_star_is_also_in_train": _star_overlap(train, test),
        },
        "notebook_split": {
            "random_forest": _round_metrics(forest_metrics),
            "random_forest_tuned": _round_metrics(tuned_metrics),
            "multilayer_perceptron": _round_metrics(mlp_metrics),
            "snr_threshold": _round_metrics(baseline),
        },
        "star_holdout": {
            "random_forest": _round_metrics(star_metrics),
            "n_train": int(len(star_train)),
            "n_test": int(len(star_test)),
        },
        "period_matched_within_1pct_star_holdout": {
            "rows": int(len(period_matched_close)),
            "random_forest": _round_metrics(close_metrics),
        },
        "physics": {
            "rows": int(len(physics)),
            "flagged": flagged,
            "clear": int((physics["PHYSICS_FLAG_FINAL"] == 0).sum()),
            "flag_radius": int(physics["flag_radius_physics"].sum()),
            "flag_snr": int(physics["flag_snr_physics"].sum()),
            "flag_duration": int(physics["flag_duration_physics"].sum()),
            "median_rp_re": round(float(physics["Rp_Re"].median()), 6),
            "median_snr_est": round(float(physics["SNR_est"].median()), 6),
            "median_a_au": round(float(physics["a_AU"].median()), 6),
            "radius_classes": _class_counts(physics),
            "followup": populations,
        },
        "feature_importances": importances,
    }

    save_roc(
        [
            ("Random forest", test["label"].to_numpy(), forest_probability),
            ("Tuned forest", test["label"].to_numpy(), tuned_probability),
            ("MLP", test["label"].to_numpy(), mlp_probability),
            ("Star holdout", star_test["label"].to_numpy(), star_probability),
        ],
        figure_dir / "roc.png",
    )
    save_importances(
        FEATURE_COLUMNS,
        forest.feature_importances_,
        figure_dir / "feature_importance.png",
    )
    save_confusion(
        forest_metrics["confusion_matrix"],
        figure_dir / "confusion_matrix.png",
        "Random forest, stratified row split",
    )
    save_radius_hist(physics["Rp_Re"], figure_dir / "radius_distribution.png")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _star_overlap(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float | int]:
    shared = test["kepid"].isin(set(train["kepid"]))
    return {"count": int(shared.sum()), "fraction": round(float(shared.mean()), 6)}
