"""Tests de la segmentation : unitaires (mini-jeu) + contrôles sur vraies données."""
import numpy as np
import pandas as pd
import pytest

from src.prep import DATA_DIR
from src.segmentation import (
    SEGMENTS,
    classify,
    intermittency_by_category,
    load_silver,
    segment_items,
    segment_shares,
)

# ---------------------------------------------------------------------------
# Unitaires — tournent partout (pas besoin des données réelles)
# ---------------------------------------------------------------------------

def test_classify_quadrants():
    assert classify(1.0, 0.0) == "smooth"
    assert classify(1.0, 0.6) == "erratic"
    assert classify(2.0, 0.0) == "intermittent"
    assert classify(2.0, 0.6) == "lumpy"
    assert classify(float("nan"), float("nan")) == "no_demand"


def test_classify_boundaries():
    # seuils inclusifs du haut : ADI>=1.32 et CV²>=0.49 basculent dans le quadrant supérieur
    assert classify(1.32, 0.49) == "lumpy"
    assert classify(1.31, 0.48) == "smooth"


@pytest.fixture
def toy_long():
    # 5 articles conçus pour tomber chacun dans un segment distinct (6 jours, tous train).
    seqs = {
        "SMOOTH": [3, 3, 3, 3, 3, 3],      # adi=1, cv2=0
        "ERRATIC": [1, 10, 1, 10, 1, 10],  # adi=1, cv2>=0.49
        "INTERM": [0, 0, 5, 0, 0, 5],      # adi=3, cv2=0
        "LUMPY": [0, 0, 1, 0, 0, 10],      # adi=3, cv2>=0.49
        "NODEM": [0, 0, 0, 0, 0, 0],       # jamais vendu -> no_demand
    }
    rows = []
    for item, seq in seqs.items():
        cat = "HOBBIES" if item in ("INTERM", "LUMPY", "NODEM") else "FOODS"
        for i, v in enumerate(seq, start=1):
            rows.append(
                {"item_id": item, "dept_id": cat + "_1", "cat_id": cat,
                 "store_id": "CA_1", "sales": v, "d_num": i, "split": "train"}
            )
    return pd.DataFrame(rows)


def test_segment_items_assigns_expected(toy_long):
    seg = segment_items(toy_long).set_index("item_id")
    assert seg.loc["SMOOTH", "segment"] == "smooth"
    assert seg.loc["ERRATIC", "segment"] == "erratic"
    assert seg.loc["INTERM", "segment"] == "intermittent"
    assert seg.loc["LUMPY", "segment"] == "lumpy"
    assert seg.loc["NODEM", "segment"] == "no_demand"
    assert np.isnan(seg.loc["NODEM", "adi"])          # ADI indéfini pour no_demand
    assert seg.loc["INTERM", "adi"] == pytest.approx(3.0)


def test_segment_shares_sum_to_one(toy_long):
    seg = segment_items(toy_long)
    shares = segment_shares(seg)
    assert shares["pct_items"].sum() == pytest.approx(1.0)


def test_intermittency_hypothesis_on_toy(toy_long):
    # Jeu construit pour que HOBBIES soit plus intermittent que FOODS.
    cat = intermittency_by_category(segment_items(toy_long))
    assert cat.loc["HOBBIES", "pct_intermittent"] > cat.loc["FOODS", "pct_intermittent"]


# ---------------------------------------------------------------------------
# Données réelles — ignorés si les CSV / le parquet silver sont absents (CI)
# ---------------------------------------------------------------------------

_has_data = (DATA_DIR / "silver_sales_long.parquet").exists() or (
    DATA_DIR / "sales_train_evaluation.csv"
).exists()
real_data = pytest.mark.skipif(not _has_data, reason="Données M5 absentes (normal sur la CI).")


@pytest.fixture(scope="module")
def seg_real():
    return segment_items(load_silver())


@real_data
def test_all_items_segmented(seg_real):
    assert len(seg_real) == 3049
    assert set(seg_real["segment"]) <= set(SEGMENTS)


@real_data
def test_counts_consistent(seg_real):
    assert (seg_real["n_pos"] <= seg_real["n_days"]).all()
    defined = seg_real["adi"].notna()
    assert (seg_real.loc[defined, "adi"] >= 1.0).all()
