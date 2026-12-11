"""Tests unitaires des métriques sur une série jouet aux valeurs connues.

Ne dépend que de pandas / numpy (tourne sur la CI).

Série de l'article X (segment intermittent) :
  train d_1..d_4 : ventes [0, 2, 0, 0]
    -> |diff| à un pas = [2, 2, 0] -> échelle (naïf) = 4/3
  test  d_5..d_6 : ventes [1, 0]

Modèle M : prévision [0.5, 0.5]
  MAE  = (|0.5-1| + |0.5-0|) / 2 = 0.5
  MASE = 0.5 / (4/3) = 0.375
  biais= (−0.5 + 0.5) / (1+0) = 0.0
  cumul= (0.5+0.5) − (1+0) = 0.0

Modèle Zero : prévision [0, 0]
  MAE  = (1 + 0)/2 = 0.5
  biais= (−1 + 0)/1 = −1.0  (−100 %)
  cumul= 0 − 1 = −1.0
"""
import numpy as np
import pandas as pd
import pytest

from src.metrics import gold_metrics, naive_scale, per_item_metrics


@pytest.fixture
def toy():
    long = pd.DataFrame(
        {
            "item_id": ["X"] * 6,
            "d_num": [1, 2, 3, 4, 5, 6],
            "sales": [0, 2, 0, 0, 1, 0],
            "split": ["train", "train", "train", "train", "test", "test"],
        }
    )
    forecasts = pd.DataFrame(
        {
            "item_id": ["X", "X", "X", "X"],
            "model": ["M", "M", "Zero", "Zero"],
            "d_num": [5, 6, 5, 6],
            "forecast": [0.5, 0.5, 0.0, 0.0],
        }
    )
    segments = pd.DataFrame({"item_id": ["X"], "segment": ["intermittent"]})
    return long, forecasts, segments


def test_naive_scale(toy):
    long, _, _ = toy
    scale = naive_scale(long)
    assert scale.loc["X"] == pytest.approx(4 / 3)


def test_per_item_mae_mase_cumul(toy):
    long, forecasts, segments = toy
    pim = per_item_metrics(forecasts, long, segments).set_index("model")
    assert pim.loc["M", "mae"] == pytest.approx(0.5)
    assert pim.loc["M", "mase"] == pytest.approx(0.375)
    assert pim.loc["M", "cum_error"] == pytest.approx(0.0)
    assert pim.loc["Zero", "mae"] == pytest.approx(0.5)
    assert pim.loc["Zero", "cum_error"] == pytest.approx(-1.0)


def test_segment_bias(toy):
    long, forecasts, segments = toy
    gm = gold_metrics(forecasts, long, segments).set_index("model")
    assert gm.loc["M", "bias"] == pytest.approx(0.0)
    assert gm.loc["Zero", "bias"] == pytest.approx(-1.0)   # piège MAE : −100 %


def test_zero_scale_item_excluded_from_mase():
    # Article Z jamais vendu en train -> échelle 0 -> MASE = NaN (exclu).
    long = pd.DataFrame(
        {
            "item_id": ["Z"] * 4,
            "d_num": [1, 2, 3, 4],
            "sales": [0, 0, 0, 1],
            "split": ["train", "train", "test", "test"],
        }
    )
    forecasts = pd.DataFrame(
        {"item_id": ["Z", "Z"], "model": ["M", "M"], "d_num": [3, 4], "forecast": [0.2, 0.2]}
    )
    segments = pd.DataFrame({"item_id": ["Z"], "segment": ["no_demand"]})
    pim = per_item_metrics(forecasts, long, segments)
    assert np.isnan(pim["mase"].iloc[0])
