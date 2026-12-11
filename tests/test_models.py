"""Tests de models.py.

Les helpers purs (zero_forecast, reshape_forecast) sont testés sans
statsforecast, donc sur la CI. Le test de bout en bout statsforecast est
protégé par importorskip et ne tourne qu'en local (dépendance absente de la
CI légère).
"""
import pandas as pd
import pytest

from src.models import HORIZON, ZERO_MODEL, reshape_forecast, zero_forecast


@pytest.fixture
def mini_long():
    # 2 articles, train d_1..d_30, test d_31..d_58 (horizon réduit pour le test).
    rows = []
    for item in ("A", "B"):
        for d in range(1, 59):
            rows.append((item, d, 1 if d % 5 == 0 else 0, "train" if d <= 30 else "test"))
    return pd.DataFrame(rows, columns=["item_id", "d_num", "sales", "split"])


def test_zero_forecast_shape_and_values(mini_long):
    fc = zero_forecast(mini_long, horizon=28, last_train_day=30)
    assert len(fc) == 2 * 28                       # 2 articles × horizon
    assert (fc["forecast"] == 0).all()
    assert fc["model"].unique().tolist() == [ZERO_MODEL]
    assert fc["d_num"].min() == 31 and fc["d_num"].max() == 58


def test_reshape_forecast_wide_to_long():
    wide = pd.DataFrame(
        {
            "unique_id": ["A", "A"],
            "ds": [31, 32],
            "Naive": [0.0, 0.0],
            "TSB": [0.3, 0.3],
        }
    )
    long = reshape_forecast(wide)
    assert set(long.columns) == {"item_id", "model", "d_num", "forecast"}
    assert set(long["model"]) == {"Naive", "TSB"}
    assert len(long) == 4                            # 2 jours × 2 modèles


def test_build_forecasts_end_to_end(mini_long):
    pytest.importorskip("statsforecast")
    from src.models import build_forecasts

    fc = build_forecasts(mini_long, horizon=28, last_train_day=30)
    expected_models = {"Zero", "Naive", "SeasonalNaive", "WindowAverage",
                       "CrostonClassic", "CrostonSBA", "TSB"}
    assert set(fc["model"]) == expected_models
    assert set(fc.columns) == {"item_id", "model", "d_num", "forecast", "origin"}
    # chaque article × modèle a exactement HORIZON prévisions
    counts = fc.groupby(["item_id", "model"], observed=True).size()
    assert (counts == HORIZON).all()
    assert fc["d_num"].min() == 31 and fc["d_num"].max() == 58
    assert (fc["origin"] == 30).all()
