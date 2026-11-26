#!/usr/bin/env python3
"""Train the classifiers and write results/metrics.json plus the figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exoplanet_clf.experiment import run


def main() -> None:
    summary = run(ROOT / "data", ROOT / "results")
    catalog = summary["catalog"]
    forest = summary["notebook_split"]["random_forest"]
    tuned = summary["notebook_split"]["random_forest_tuned"]
    physics = summary["physics"]
    print(f"Joined rows: {catalog['joined_rows']:,}")
    print(f"Labeled rows: {catalog['labeled_rows']:,}")
    print(
        "Random forest accuracy "
        f"{forest['accuracy']:.3f}, ROC AUC {forest['roc_auc']:.3f}, "
        f"false-positive rate {forest['false_positive_rate']:.3f}"
    )
    print(f"Tuned forest ROC AUC {tuned['roc_auc']:.3f}")
    print(f"Physics flags: {physics['flagged']:,} of {physics['rows']:,}")
    print(json.dumps(summary["notebook_split"]["snr_threshold"], indent=2))
    print("Wrote", ROOT / "results" / "metrics.json")


if __name__ == "__main__":
    main()
