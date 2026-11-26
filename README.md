# Exoplanet classification using machine learning

Tannay Gondkar, November–December 2025.

This project separates planet-like Kepler transit signals from false positives, then flags signals whose size, signal-to-noise, or duration is hard to reconcile with a planet. It is the reproducible form of the `Exoplanets.ipynb` analysis. The catalog is the NASA Kepler Q1–Q17 DR25 threshold-crossing event (TCE) table joined to the cumulative Kepler Objects of Interest (KOI) table.

## Results

The join produces **37,901** rows from **34,032** TCEs and **9,564** KOIs. After dropping rows with no disposition or a missing feature, **15,797** signals remain: 8,032 planet-like (confirmed or candidate) and 7,765 false positives.

| Model | Split | Accuracy | ROC AUC | False-positive rate |
| --- | --- | ---: | ---: | ---: |
| Random forest | Stratified rows, as in the notebook | 0.851 | 0.922 | 0.164 |
| Random forest, tuned | Same split. Parameters from the notebook search | 0.854 | 0.928 | 0.141 |
| Multilayer perceptron (64, 32) | Same split | 0.829 | 0.906 | 0.210 |
| Catalog SNR threshold | Same split | 0.610 | 0.559 | 0.698 |
| Random forest | Entire stars held out | 0.841 | 0.909 | 0.156 |
| Random forest | Period-matched KOI, stars held out | 0.858 | 0.930 | 0.160 |

The SNR threshold is chosen on the training fold. At that cut the recall is 0.91 and the false-positive rate is 0.70. The forest keeps a recall of 0.87 and brings the false-positive rate down to 0.16.

A physics screen on all 37,901 joined rows flags **8,005** signals: radius below 0.3 or above 30 Earth radii (2,451), estimated SNR below 5 (1,119), or a transit duration more than three times longer or shorter than the geometric expectation (5,238). A signal can fail more than one of these. Median estimated radius is 2.50 Earth radii, median estimated SNR is 66, and median semi-major axis is 0.165 AU.

Of the signals that pass the screen, carry a candidate or confirmed KOI label, and agree with that KOI in period to 1%, 743 are Earth-size, 1,177 are super-Earths, and 1,552 are mini-Neptunes. These are catalog signals that survive the screen, not new planet discoveries.

Figures from this run:

![ROC curves](results/figures/roc.png)

![Feature importance](results/figures/feature_importance.png)

![Confusion matrix](results/figures/confusion_matrix.png)

![Radius distribution](results/figures/radius_distribution.png)

## Method

Each TCE contributes the orbital period, transit duration, transit depth, impact parameter, catalog model signal-to-noise, and stellar radius. Planet radius is estimated from the depth, which is stored in parts per million:

`Rp / R_star = sqrt(depth)`, then converted to Earth radii with `R_sun = 109.2 R_earth`. Estimates above 100 Earth radii are treated as missing.

The positive class is a KOI disposition of confirmed or candidate. False positive is the negative class. The notebook attached labels by a left join on Kepler ID, so a star with several KOIs contributes several rows per TCE. On that split, 2,669 of 3,950 test rows (68%) come from a star that also appears in training. Holding entire stars out, and keeping only the KOI whose period matches the TCE to 1%, does not remove the result: ROC AUC stays between 0.91 and 0.93.

The tuned forest uses the parameters selected in the notebook (`n_estimators=200`, `min_samples_leaf=3`, unlimited depth, `class_weight='balanced'`). The search itself was a 12-draw randomized search scored on F1.

The physics columns recompute radius, semi-major axis from Kepler's third law with `M_star ≈ R_star^0.8`, a duration residual that includes the impact parameter, and an SNR estimate that assumes 100 ppm noise, a 30-minute cadence, and a four-year baseline. The catalog model SNR is a separate input to the classifier. The most useful forest features are orbital period, estimated radius, and catalog SNR.

## What this repository does not do

The inputs are catalog rows, not the photometric light curves. Nothing here recomputes a discrete wavelet transform or a Box Least Squares periodogram. Those steps sit inside the Kepler pipeline that produced the TCE table: the transit search uses a wavelet-based matched filter, and the period, duration, depth, and model SNR are its outputs. The neural network in this repository is a multilayer perceptron on those tabular features. It is not a convolutional network on flux samples.

The original notebook is kept at `notebooks/original/Exoplanets.ipynb`. Local file paths in that file have been pointed at `data/`.

## Run

```bash
pip install -r requirements.txt
python scripts/run_experiment.py
pytest
```

`scripts/run_experiment.py` rewrites `results/metrics.json` and the figures. The walkthrough notebook is `notebooks/exoplanet_classification.ipynb`.

## Data

`data/q1_q17_dr25_tce.csv` and `data/cumulative_koi.csv` are extracts from the NASA Exoplanet Archive. The TCE table is the fixed Q1–Q17 DR25 delivery (34,032 rows, including rogue TCEs). The KOI extract has 9,564 rows, the same count as the cumulative snapshot used when the notebook was run on 22 November 2025. See `data/README.md` for the citation.

## Layout

```
data/                          Kepler TCE and KOI extracts
notebooks/exoplanet_classification.ipynb
notebooks/original/Exoplanets.ipynb
src/exoplanet_clf/             join, physics, models, figures
scripts/run_experiment.py
results/metrics.json
results/figures/
tests/
```
