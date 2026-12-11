"""Tests unitaires de prep.py sur un mini-jeu synthétique (sans fichiers réels)."""
import pandas as pd
import pytest

from src.prep import add_calendar, add_split, to_long, trim_not_listed


@pytest.fixture
def raw():
    # 2 articles en CA_1 + 1 en TX_1 (doit être filtré). Jours d_1..d_3.
    sales = pd.DataFrame(
        {
            "id": ["A_CA", "B_CA", "A_TX"],
            "item_id": ["FOODS_A", "FOODS_B", "FOODS_A"],
            "dept_id": ["FOODS_1"] * 3,
            "cat_id": ["FOODS"] * 3,
            "store_id": ["CA_1", "CA_1", "TX_1"],
            "state_id": ["CA", "CA", "TX"],
            "d_1": [0, 0, 7],
            "d_2": [0, 2, 7],
            "d_3": [5, 0, 7],
        }
    )
    calendar = pd.DataFrame(
        {
            "d": ["d_1", "d_2", "d_3"],
            "date": ["2011-01-29", "2011-01-30", "2011-01-31"],
            "wm_yr_wk": [11101, 11101, 11102],
            "event_name_1": [None, None, None],
            "event_type_1": [None, None, None],
            "snap_CA": [0, 1, 0],
        }
    )
    # FOODS_A (CA_1) n'a PAS de prix en semaine 11101 => d_1, d_2 « pas encore listé ».
    prices = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "CA_1"],
            "item_id": ["FOODS_A", "FOODS_B", "FOODS_B"],
            "wm_yr_wk": [11102, 11101, 11102],
            "sell_price": [1.5, 2.0, 2.0],
        }
    )
    return sales, calendar, prices


def test_to_long_filters_store_and_melts(raw):
    sales, _, _ = raw
    long = to_long(sales, store_id="CA_1")
    assert (long["store_id"] == "CA_1").all()        # TX_1 écarté
    assert len(long) == 2 * 3                          # 2 articles × 3 jours
    assert long["sales"].dtype == "int16"
    assert long["d_num"].tolist()[:3] == [1, 1, 1] or long["d_num"].max() == 3


def test_trim_removes_not_listed(raw):
    sales, calendar, prices = raw
    long = trim_not_listed(add_calendar(to_long(sales, "CA_1"), calendar), prices)
    # FOODS_A ne garde que d_3 (1) ; FOODS_B garde d_1,d_2,d_3 (3) => 4 lignes.
    assert len(long) == 4
    assert long["sell_price"].notna().all()            # 0 % de lignes sans prix
    foods_a_days = sorted(long.loc[long["item_id"] == "FOODS_A", "d_num"])
    assert foods_a_days == [3]


def test_split_assignment(raw):
    sales, calendar, prices = raw
    long = add_split(
        trim_not_listed(add_calendar(to_long(sales, "CA_1"), calendar), prices),
        last_train_day=2,
    )
    assert set(long.loc[long["d_num"] <= 2, "split"]) == {"train"}
    assert set(long.loc[long["d_num"] > 2, "split"]) == {"test"}
