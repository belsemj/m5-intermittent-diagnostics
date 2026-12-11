"""Tests du moteur de diagnostic (règles R1/R3/R2 + ordre primaire/secondaire).

Un cas déclenché et un cas non déclenché par règle (cahier §12 S4). Ne dépend
que de pandas / numpy, donc tourne sur la CI.
"""
import numpy as np
import pandas as pd

from src.diagnostics.engine import audit
from src.diagnostics.rules import rule_dormant, rule_inflated, rule_spike

CFG = {
    "r1_dormant": {"window_days": 90, "min_forecast_units": 1},
    "r2_inflated": {"ratio": 3, "min_excess_units": 5, "trailing_days": 90, "horizon": 28},
    "r3_spike": {"lookback_days": 56, "multiplier": 5, "min_units": 10, "ref_percentile": 90},
}


# --- R1 dormant ---------------------------------------------------------------
def test_r1_triggered():
    trig, ev = rule_dormant(
        sales_last_window=0, sum_forecast=6, window_days=90, min_forecast_units=1
    )
    assert trig and ev["sum_forecast_28d"] == 6.0


def test_r1_not_triggered_recent_sales():
    trig, _ = rule_dormant(
        sales_last_window=4, sum_forecast=6, window_days=90, min_forecast_units=1
    )
    assert not trig


# --- R3 spike -----------------------------------------------------------------
def test_r3_triggered():
    window = np.array([0, 0, 25, 0, 1])          # pic à 25
    trig, ev = rule_spike(window, ref_p90=2.0, multiplier=5, min_units=10)
    assert trig and ev["peak_value"] == 25.0 and ev["threshold"] == 10.0


def test_r3_not_triggered_small_peak():
    window = np.array([0, 3, 8, 2, 0])           # max 8 < 5×2 et < 10
    trig, _ = rule_spike(window, ref_p90=2.0, multiplier=5, min_units=10)
    assert not trig


# --- R2 inflated --------------------------------------------------------------
def test_r2_triggered():
    # rythme 0.1/j -> baseline 2.8 ; seuil 3×max(2.8,1)=8.4 ; prévision 20 > 8.4 ; excès 17.2
    trig, ev = rule_inflated(
        rate_recent=0.1, sum_forecast=20, ratio=3, min_excess_units=5, horizon=28
    )
    assert trig and ev["excess_units"] > 5


def test_r2_not_triggered_in_line_with_rate():
    trig, _ = rule_inflated(
        rate_recent=0.1, sum_forecast=5, ratio=3, min_excess_units=5, horizon=28
    )
    assert not trig


# --- Moteur : ordre primaire/secondaire --------------------------------------
def test_audit_primary_is_r1_before_r2():
    # Article sans vente récente mais forte prévision -> R1 (primaire) et R2 (secondaire).
    long = pd.DataFrame(
        {
            "item_id": ["D"] * 102,
            "d_num": list(range(1, 103)),
            "sales": [0] * 102,
            "split": ["train"] * 100 + ["test"] * 2,
        }
    )
    forecasts = pd.DataFrame(
        {
            "item_id": ["D", "D"],
            "model": ["CrostonClassic", "CrostonClassic"],
            "d_num": [101, 102],
            "forecast": [10.0, 10.0],
        }
    )
    diag = audit(forecasts, long, cfg=CFG, last_train_day=100, run_ts="2026-01-01T00:00:00+00:00")
    rules = diag.set_index("rule_id")["is_primary"]
    assert bool(rules.loc["R1"]) is True          # R1 = cause primaire
    assert bool(rules.loc["R2"]) is False         # R2 = drapeau secondaire
    assert "evidence" in diag.columns and diag["config_hash"].notna().all()


def test_audit_healthy_forecast_no_diagnostic():
    # Ventes régulières + prévision alignée -> aucun diagnostic.
    long = pd.DataFrame(
        {
            "item_id": ["H"] * 102,
            "d_num": list(range(1, 103)),
            "sales": [2] * 100 + [2, 2],
            "split": ["train"] * 100 + ["test"] * 2,
        }
    )
    forecasts = pd.DataFrame(
        {
            "item_id": ["H", "H"],
            "model": ["TSB", "TSB"],
            "d_num": [101, 102],
            "forecast": [2.0, 2.0],
        }
    )
    diag = audit(forecasts, long, cfg=CFG, last_train_day=100, run_ts="2026-01-01T00:00:00+00:00")
    assert diag.empty
