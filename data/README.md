# Catalog extracts

Both files were downloaded from the NASA Exoplanet Archive TAP service (`https://exoplanetarchive.ipac.caltech.edu/TAP/sync`).

| File | Archive table | Rows | Role |
| --- | --- | ---: | --- |
| `q1_q17_dr25_tce.csv` | `q1_q17_dr25_tce` | 34,032 | Kepler Q1–Q17 DR25 threshold-crossing events |
| `cumulative_koi.csv` | `cumulative` | 9,564 | Kepler Objects of Interest, cumulative dispositions |

The TCE extract keeps the 26 columns used in the original notebook (identifiers, period, epoch, impact, duration, depth, model SNR, planet radius, equilibrium temperature, insolation, and stellar parameters, each with its uncertainty where the archive provides one). The KOI extract keeps the disposition, score, period, duration, depth, planet radius, stellar radius, and stellar mass.

The DR25 TCE table is a fixed delivery: 34,032 events, of which the archive flags 1,498 as rogue. This project keeps the rogue rows, matching the notebook. The cumulative KOI table is updated by the archive; this extract has the same 9,564 rows as the snapshot dated 22 November 2025 in the notebook filenames.

Cite the NASA Exoplanet Archive for the tables. The DR25 TCE release is described in Twicken et al. (2016), *The Kepler Science Data Processing Pipeline*.
