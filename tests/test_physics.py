import pandas as pd

from exoplanet_clf.dataset import LABEL_MAP, add_label, add_radius_feature
from exoplanet_clf.physics import add_followup_flags, add_physics, radius_class


def test_label_map_matches_the_notebook():
    frame = pd.DataFrame(
        {"koi_disposition": ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE", None]}
    )
    labeled = add_label(frame)
    assert labeled["label"].tolist()[:3] == [1, 1, 0]
    assert pd.isna(labeled["label"].iloc[3])
    assert set(LABEL_MAP) == {"CONFIRMED", "CANDIDATE", "FALSE POSITIVE"}


def test_radius_cap_drops_unphysical_estimates():
    frame = pd.DataFrame({"tce_depth": [1e6, 100.0], "tce_sradius": [2.0, 1.0]})
    estimated = add_radius_feature(frame)
    # depth of 1 (fractional, after /1e6) and R=2 Rsun -> 2 * 109.2 > 100, so missing
    assert pd.isna(estimated.loc[0, "Rp_est"])
    assert estimated.loc[1, "Rp_est"] == (100.0 / 1e6) ** 0.5 * 1.0 * 109.2


def test_followup_flag_catches_a_huge_radius_and_ignores_a_quiet_earth():
    quiet = {
        "tce_period": 10.0,
        "tce_duration": 3.0,
        "tce_depth": 100.0,
        "tce_impact": 0.2,
        "tce_sradius": 1.0,
        "tce_steff": 5772.0,
        "tce_eqt": 280.0,
        "tce_model_snr": 20.0,
    }
    huge = dict(quiet)
    huge["tce_depth"] = 200_000.0
    huge["tce_sradius"] = 10.0
    frame = add_followup_flags(add_physics(pd.DataFrame([quiet, huge])))
    assert frame.loc[0, "PHYSICS_FLAG_FINAL"] == 0
    assert frame.loc[1, "flag_radius_physics"] == 1
    assert radius_class(frame.loc[0, "Rp_Re"]) in {"Earth-size", "Super-Earth"}
