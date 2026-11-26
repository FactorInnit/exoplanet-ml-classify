from pathlib import Path

from exoplanet_clf.dataset import (
    add_label,
    add_radius_feature,
    join_on_kepid,
    labeled_sample,
    load_catalogs,
)
from exoplanet_clf.physics import add_followup_flags, add_physics

DATA = Path(__file__).resolve().parents[1] / "data"


def test_joined_catalog_matches_the_notebook_counts():
    tce, koi = load_catalogs(DATA)
    joined = add_radius_feature(add_label(join_on_kepid(tce, koi)))
    labeled = labeled_sample(joined)
    physics = add_followup_flags(add_physics(joined))

    assert len(tce) == 34032
    assert len(koi) == 9564
    assert len(joined) == 37901
    assert len(labeled) == 15797
    assert int((labeled["label"] == 1).sum()) == 8032
    assert int((labeled["label"] == 0).sum()) == 7765
    assert int(physics["PHYSICS_FLAG_FINAL"].sum()) == 8005
    assert round(float(physics["Rp_Re"].median()), 6) == 2.502414
