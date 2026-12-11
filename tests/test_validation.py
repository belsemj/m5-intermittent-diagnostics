"""Tests de la validation par injection de fautes.

Parties pures (répartition, injecteurs, métriques) testées sans statsforecast,
donc sur la CI. L'end-to-end est protégé par importorskip.
"""
import numpy as np
import pandas as pd
import pytest

from src.injectors import inject_dormant, inject_inflated, inject_spike, spike_value
from src.validation import assign_faults, evaluate, r2_recall_by_band


# --- Répartition des groupes --------------------------------------------------
def test_assign_faults_disjoint_and_sized():
    items = [f"X{i}" for i in range(100)]
    fm = assign_faults(items, seed=7, fault_frac=0.1)
    counts = fm.value_counts().to_dict()
    assert counts["inflated"] == 10 and counts["dormant"] == 10 and counts["spike"] == 10
    assert counts["none"] == 70


def test_assign_faults_reproducible():
    items = [f"X{i}" for i in range(50)]
    assert assign_faults(items, seed=3).equals(assign_faults(items, seed=3))


# --- Injecteurs ---------------------------------------------------------------
def test_inject_inflated_scales_targets_only():
    fc = pd.DataFrame(
        {"item_id": ["A", "A", "B"], "model": ["M"] * 3, "d_num": [1, 2, 1],
         "forecast": [1.0, 2.0, 5.0]}
    )
    out = inject_inflated(fc, {"A": 3.0})
    assert out.loc[out["item_id"] == "A", "forecast"].tolist() == [3.0, 6.0]
    assert out.loc[out["item_id"] == "B", "forecast"].tolist() == [5.0]


def test_inject_dormant_zeros_recent_window():
    long = pd.DataFrame(
        {"item_id": ["A"] * 5, "d_num": [1, 2, 3, 4, 5], "sales": [2, 2, 2, 2, 2],
         "split": ["train"] * 4 + ["test"]}
    )
    out = inject_dormant(long, ["A"], window_days=2, last_train_day=4)
    # jours train > 4-2=2 -> d_3, d_4 mis à 0 ; d_1,d_2 intacts ; test intact
    assert out.set_index("d_num")["sales"].to_dict() == {1: 2, 2: 2, 3: 0, 4: 0, 5: 2}


def test_spike_value_formula():
    assert spike_value(0.5) == 20.0      # max(20, 10)
    assert spike_value(3.0) == 60.0      # max(20, 60)
    assert spike_value(float("nan")) == 20.0


def test_inject_spike_sets_day():
    long = pd.DataFrame(
        {"item_id": ["A"] * 3, "d_num": [1, 2, 3], "sales": [0, 1, 0],
         "split": ["train"] * 3}
    )
    out = inject_spike(long, {"A": (2, 60.0)})
    assert out.set_index("d_num").loc[2, "sales"] == 60.0


# --- Métriques (scénario à valeurs connues) -----------------------------------
@pytest.fixture
def scenario():
    fault_map = pd.Series(
        {"I1": "inflated", "I2": "inflated", "D1": "dormant", "S1": "spike",
         "N1": "none", "N2": "none"},
        name="injected_fault",
    )
    diag = pd.DataFrame(
        [
            {"item_id": "I1", "rule_id": "R2", "is_primary": True},
            {"item_id": "I2", "rule_id": "R2", "is_primary": True},
            {"item_id": "D1", "rule_id": "R1", "is_primary": True},
            {"item_id": "S1", "rule_id": "R2", "is_primary": True},   # S1 mal classé
            {"item_id": "N2", "rule_id": "R1", "is_primary": True},   # faux positif intact
        ]
    )
    factors = {"I1": 2.0, "I2": 6.0}
    return fault_map, diag, factors


def test_evaluate_precision_recall(scenario):
    fault_map, diag, factors = scenario
    _, metrics, fp_rate = evaluate(fault_map, diag, factors, seed=0)
    m = metrics.set_index("rule")
    # R2 : TP=2 (I1,I2), FP=1 (S1) -> P=2/3, R=1, F1=0.8
    assert m.loc["R2", "precision"] == pytest.approx(2 / 3)
    assert m.loc["R2", "recall"] == pytest.approx(1.0)
    assert m.loc["R2", "f1"] == pytest.approx(0.8)
    # R1 : TP=1 (D1), FP=1 (N2) -> P=0.5, R=1
    assert m.loc["R1", "precision"] == pytest.approx(0.5)
    # R3 : jamais détecté -> rappel 0
    assert m.loc["R3", "recall"] == pytest.approx(0.0)
    # faux positifs intacts : N2 flaggé sur {N1,N2} -> 0.5
    assert fp_rate == pytest.approx(0.5)


def test_r2_recall_by_band(scenario):
    fault_map, diag, factors = scenario
    per_item, _, _ = evaluate(fault_map, diag, factors, seed=0)
    band = r2_recall_by_band(per_item).set_index("band")["recall"].to_dict()
    assert band["1.5-3"] == pytest.approx(1.0)      # I1 (×2.0) détecté R2
    assert band["5-10"] == pytest.approx(1.0)       # I2 (×6.0) détecté R2


# --- End-to-end (nécessite statsforecast) -------------------------------------
def test_run_validation_end_to_end():
    pytest.importorskip("statsforecast")
    from src.models import build_forecasts
    from src.validation import run_validation

    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        item = f"IT_{i:02d}"
        for d in range(1, 159):
            rows.append((item, d, int(rng.poisson(1)), "train" if d <= 130 else "test"))
    long = pd.DataFrame(rows, columns=["item_id", "d_num", "sales", "split"])
    forecasts = build_forecasts(long, horizon=28, last_train_day=130)

    per_item, metrics, fp_rate = run_validation(
        long, forecasts, model="CrostonSBA", seed=1, last_train_day=130
    )
    assert set(metrics["rule"]) == {"R1", "R2", "R3"}
    assert {"injected_fault", "detected_primary", "matched"} <= set(per_item.columns)
    assert 0.0 <= fp_rate <= 1.0
