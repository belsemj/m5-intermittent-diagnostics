"""Préparation des données M5 pour un magasin (par défaut CA_1).

Chaîne : filtre magasin → large vers long → jointure calendrier (dates,
événements, SNAP) → trim des zéros « pas encore listé » (jointure prix) →
colonne split (train / test).

Les fonctions sont pures (DataFrame -> DataFrame) pour être testables sans
fichiers. `build()` orchestre, `main()` écrit la table silver en Parquet.

Usage :
    python -m src.prep --store CA_1 --last-train-day 1913
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

STORE_ID = "CA_1"
LAST_TRAIN_DAY = 1913          # train : d_1 .. d_1913 ; test : d_1914 .. d_1941
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_COLS = ["d", "date", "wm_yr_wk", "event_name_1", "event_type_1", "snap_CA"]


def load_raw(data_dir: str | Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lit les 3 CSV M5 bruts."""
    data_dir = Path(data_dir)
    sales = pd.read_csv(data_dir / "sales_train_evaluation.csv")
    calendar = pd.read_csv(data_dir / "calendar.csv")
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    return sales, calendar, prices


def to_long(sales: pd.DataFrame, store_id: str = STORE_ID) -> pd.DataFrame:
    """Filtre le magasin et passe du format large (d_1..d_N) au format long."""
    sales = sales[sales["store_id"] == store_id].copy()
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(
        id_vars=ID_COLS, value_vars=day_cols, var_name="d", value_name="sales"
    )
    long["d_num"] = long["d"].str.removeprefix("d_").astype("int32")
    long["sales"] = long["sales"].astype("int16")  # équivalent ShortType
    return long


def add_calendar(long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Joint les colonnes calendrier (date, semaine, événements, SNAP Californie)."""
    long = long.merge(calendar[CAL_COLS], on="d", how="left")
    long["date"] = pd.to_datetime(long["date"])
    return long


def trim_not_listed(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Retire les jours « pas encore listé » par jointure interne avec les prix.

    Un article n'a de prix qu'à partir de la semaine où il entre à l'assortiment ;
    la jointure interne sur (store_id, item_id, wm_yr_wk) supprime donc les jours
    antérieurs (sans prix). Après cette étape, aucune ligne n'est sans prix.
    """
    return long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="inner")


def add_split(long: pd.DataFrame, last_train_day: int = LAST_TRAIN_DAY) -> pd.DataFrame:
    """Ajoute la colonne split : train (d_num <= last_train_day) ou test."""
    long = long.copy()
    long["split"] = pd.Series(
        ["test" if n > last_train_day else "train" for n in long["d_num"]],
        index=long.index,
        dtype="category",
    )
    return long


def build(
    data_dir: str | Path = DATA_DIR,
    store_id: str = STORE_ID,
    last_train_day: int = LAST_TRAIN_DAY,
) -> pd.DataFrame:
    """Construit la table silver_sales_long complète pour un magasin."""
    sales, calendar, prices = load_raw(data_dir)
    long = to_long(sales, store_id)
    long = add_calendar(long, calendar)
    long = trim_not_listed(long, prices)
    long = add_split(long, last_train_day)
    return long.sort_values(["item_id", "d_num"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation M5 -> silver_sales_long")
    parser.add_argument("--store", default=STORE_ID)
    parser.add_argument("--last-train-day", type=int, default=LAST_TRAIN_DAY)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    args = parser.parse_args()

    long = build(args.data_dir, args.store, args.last_train_day)
    out = Path(args.data_dir) / "silver_sales_long.parquet"
    long.to_parquet(out, index=False)

    n_items = long["item_id"].nunique()
    counts = long["split"].value_counts()
    print(f"Magasin {args.store} : {len(long):,} lignes, {n_items} articles.")
    print(f"  train : {counts.get('train', 0):,} lignes | test : {counts.get('test', 0):,} lignes")
    print(f"  écrit -> {out}")


if __name__ == "__main__":
    main()
