from wine_quality.data import QUALITY_THRESHOLD, TARGET, load_raw, prepare
from wine_quality.preprocessing import ALL_FEATURES


def test_load_raw_concatenates_red_and_white():
    raw = load_raw()
    assert raw.shape == (6497, 13)
    assert set(raw["type"]) == {"red", "white"}
    assert (raw["type"] == "red").sum() == 1599


def test_no_missing_values(dataset):
    assert dataset.isna().sum().sum() == 0


def test_duplicates_are_removed(dataset):
    assert not dataset.duplicated().any()
    assert len(dataset) < 6497


def test_all_features_present(dataset):
    assert set(ALL_FEATURES) <= set(dataset.columns)
    assert "type" not in dataset.columns


def test_type_is_binary_encoded(dataset):
    assert set(dataset["is_red"].unique()) == {0, 1}


def test_target_follows_quality_threshold(dataset):
    assert set(dataset[TARGET].unique()) == {0, 1}
    assert (dataset[TARGET] == (dataset["quality"] >= QUALITY_THRESHOLD)).all()


def test_prepare_keeps_duplicates_when_asked():
    raw = load_raw()
    assert len(prepare(raw, drop_duplicates=False)) == len(raw)
