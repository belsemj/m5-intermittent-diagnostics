"""Modèles de prévision à 28 jours pour la demande intermittente (M5, CA_1).

Deux familles (cahier des charges §5.2) :
  - Référence : prévision nulle, naïf, naïf saisonnier (période 7),
    moyenne mobile sur 28 jours.
  - Intermittents : Croston classique, Croston SBA, TSB (alpha_d=0.1, alpha_p=0.1).

Chaque modèle est ajusté sur les jours *train* d'un article puis prévoit
l'horizon de test (28 jours : d_1914..d_1941). Sortie : table gold_forecasts
(item_id, model, d_num, forecast, origin).

statsforecast est importé en différé (dans forecast_statsforecast) : l'import
du module et les helpers purs restent utilisables sans cette dépendance, qui
peut manquer sur la CI légère ou sur Databricks Free (cahier §3).

Usage :
    python -m src.models
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.prep import DATA_DIR, LAST_TRAIN_DAY
from src.segmentation import load_silver

HORIZON = 28
SEASON_LENGTH = 7           # naïf saisonnier : profil hebdomadaire
WINDOW = 28                 # moyenne mobile sur 28 jours
TSB_ALPHA_D = 0.1           # TSB : lissage de la demande (cahier §5.2)
TSB_ALPHA_P = 0.1           # TSB : lissage de la probabilité
ZERO_MODEL = "Zero"         # prévision nulle (référence)

FORECAST_COLS = ["item_id", "model", "d_num", "forecast", "origin"]


def statsforecast_models() -> list:
    """Liste des modèles statsforecast (référence non nulle + intermittents)."""
    from statsforecast.models import (
        TSB,
        CrostonClassic,
        CrostonSBA,
        Naive,
        SeasonalNaive,
        WindowAverage,
    )

    return [
        Naive(),
        SeasonalNaive(season_length=SEASON_LENGTH),
        WindowAverage(window_size=WINDOW),
        CrostonClassic(),
        CrostonSBA(),
        TSB(alpha_d=TSB_ALPHA_D, alpha_p=TSB_ALPHA_P),
    ]


def reshape_forecast(wide: pd.DataFrame) -> pd.DataFrame:
    """Passe la sortie large de statsforecast (une colonne par modèle) au long.

    Entrée : colonnes unique_id, ds, <Modele1>, <Modele2>, ...
    Sortie : item_id, model, d_num, forecast.
    """
    long = wide.melt(
        id_vars=["unique_id", "ds"], var_name="model", value_name="forecast"
    )
    return long.rename(columns={"unique_id": "item_id", "ds": "d_num"})


def forecast_statsforecast(
    long: pd.DataFrame, horizon: int = HORIZON, n_jobs: int = 1
) -> pd.DataFrame:
    """Ajuste les modèles statsforecast sur le train et prévoit l'horizon.

    L'horizon enchaîne automatiquement sur le dernier jour train de chaque
    article (d_1913 -> d_1914..d_1941). Renvoie un format long.
    """
    from statsforecast import StatsForecast

    train = long.loc[
        long["split"] == "train", ["item_id", "d_num", "sales"]
    ].rename(columns={"item_id": "unique_id", "d_num": "ds", "sales": "y"})

    sf = StatsForecast(models=statsforecast_models(), freq=1, n_jobs=n_jobs)
    wide = sf.forecast(df=train, h=horizon)
    return reshape_forecast(wide)


def zero_forecast(
    long: pd.DataFrame, horizon: int = HORIZON, last_train_day: int = LAST_TRAIN_DAY
) -> pd.DataFrame:
    """Prévision nulle : 0 pour chaque article sur tout l'horizon."""
    items = long["item_id"].unique()
    days = range(last_train_day + 1, last_train_day + 1 + horizon)
    idx = pd.MultiIndex.from_product([items, days], names=["item_id", "d_num"])
    out = pd.DataFrame(index=idx).reset_index()
    out["model"] = ZERO_MODEL
    out["forecast"] = 0.0
    return out[["item_id", "model", "d_num", "forecast"]]


def build_forecasts(
    long: pd.DataFrame,
    horizon: int = HORIZON,
    last_train_day: int = LAST_TRAIN_DAY,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Construit la table gold_forecasts (tous modèles réunis, horizon 28 j)."""
    sf = forecast_statsforecast(long, horizon, n_jobs)
    zero = zero_forecast(long, horizon, last_train_day)
    out = pd.concat([sf, zero], ignore_index=True)
    out["origin"] = last_train_day
    out["forecast"] = out["forecast"].astype("float64")
    return (
        out[FORECAST_COLS]
        .sort_values(["item_id", "model", "d_num"])
        .reset_index(drop=True)
    )


def main() -> None:
    long = load_silver()
    fc = build_forecasts(long)
    out = Path(DATA_DIR) / "gold_forecasts.parquet"
    fc.to_parquet(out, index=False)

    models = sorted(fc["model"].unique())
    n_items = fc["item_id"].nunique()
    print(f"{len(fc):,} prévisions | {n_items} articles × {len(models)} modèles × {HORIZON} j")
    print(f"modèles : {', '.join(models)}")
    d0, d1 = fc["d_num"].min(), fc["d_num"].max()
    print(f"origine : d_{fc['origin'].iloc[0]} | horizon : d_{d0}..d_{d1}")
    print(f"écrit -> {out}")


if __name__ == "__main__":
    main()
