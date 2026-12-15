import numpy as np
import pandas as pd
import pytest

from wine_quality.preprocessing import ALL_FEATURES, QuantileClipper, build_preprocessor


def test_clipper_learns_bounds_on_fit_only():
    train = pd.DataFrame({"a": np.arange(1000, dtype=float)})
    clipper = QuantileClipper(lower=0.01, upper=0.99).fit(train)
    test = pd.DataFrame({"a": [-500.0, 500.0, 10_000.0]})
    out = clipper.transform(test)
    assert out["a"].iloc[0] == pytest.approx(train["a"].quantile(0.01))
    assert out["a"].iloc[1] == 500.0
    assert out["a"].iloc[2] == pytest.approx(train["a"].quantile(0.99))


def test_clipper_preserves_dataframe_structure():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}, index=[10, 11, 12])
    out = QuantileClipper().fit_transform(df)
    assert list(out.columns) == ["a", "b"]
    assert list(out.index) == [10, 11, 12]


def test_clipper_works_on_numpy_arrays():
    arr = np.array([[1.0], [2.0], [100.0]])
    out = QuantileClipper(lower=0.0, upper=0.5).fit_transform(arr)
    assert isinstance(out, np.ndarray)
    assert out.max() == pytest.approx(2.0)


def test_preprocessor_outputs_standardized_features(dataset):
    X = dataset[ALL_FEATURES]
    Xt = build_preprocessor(ALL_FEATURES).fit_transform(X)
    assert Xt.shape == X.shape
    assert np.allclose(Xt.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(Xt.std(axis=0), 1, atol=1e-6)
    assert np.isfinite(Xt).all()


def test_preprocessor_reduces_skewness(dataset):
    X = dataset[ALL_FEATURES]
    pre = build_preprocessor(ALL_FEATURES).fit(X)
    names = list(pre.named_steps["log"].get_feature_names_out())
    Xt = pd.DataFrame(pre.transform(X), columns=names)
    assert abs(Xt["chlorides"].skew()) < abs(X["chlorides"].skew())
