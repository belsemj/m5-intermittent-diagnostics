"""Tests de données sur les vrais CSV M5.

Ignorés automatiquement si les fichiers ne sont pas dans data/ (donc sur la CI,
qui ne versionne pas les données). À lancer en local une fois les CSV en place.
"""
import pandas as pd
import pytest

from src.prep import DATA_DIR, LAST_TRAIN_DAY, build

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "sales_train_evaluation.csv").exists(),
    reason="Données M5 absentes de data/ (normal sur la CI).",
)

EXPECTED_DAYS = 1941
CA1_EXPECTED_ROWS = 4_788_267   # cible de reproductibilité (cahier des charges §2.3)


@pytest.fixture(scope="module")
def sales_raw():
    return pd.read_csv(DATA_DIR / "sales_train_evaluation.csv")


@pytest.fixture(scope="module")
def silver():
    return build()


def test_1941_days_before_trim(sales_raw):
    day_cols = [c for c in sales_raw.columns if c.startswith("d_")]
    assert len(day_cols) == EXPECTED_DAYS


def test_no_negative_sales(silver):
    assert (silver["sales"] >= 0).all()


def test_no_duplicate_item_day(silver):
    assert not silver.duplicated(subset=["item_id", "d"]).any()


def test_no_missing_price_after_trim(silver):
    assert silver["sell_price"].notna().all()


def test_ca1_row_count_reproducible(silver):
    # Vérifie que le trim reproduit exactement le volume attendu du cahier des charges.
    assert len(silver) == CA1_EXPECTED_ROWS


def test_split_covers_test_window(silver):
    test_days = silver.loc[silver["split"] == "test", "d_num"]
    assert test_days.min() == LAST_TRAIN_DAY + 1
    assert test_days.max() == EXPECTED_DAYS
