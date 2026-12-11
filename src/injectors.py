"""Injecteurs de fautes reproductibles pour valider le moteur de diagnostic (§6.5).

Trois fautes, correspondant chacune à une règle :
  - gonflée (R2) : la prévision est multipliée par un facteur tiré dans [1.5, 10].
  - dormant (R1) : les derniers `window_days` jours d'historique sont mis à 0
    (« pour la règle »), la prévision d'origine est conservée.
  - pic (R3)     : une vente de max(20 ; 20 × médiane non nulle) est injectée sur
    un jour des `lookback_days` derniers ; le ré-entraînement est fait en aval.

Les fonctions sont pures (données -> données) et ne dépendent que de pandas /
numpy, donc testables sans statsforecast. Le tirage aléatoire (facteurs, jours,
groupes) vit dans validation.py ; ces injecteurs reçoivent des paramètres déjà
tirés, ce qui les rend déterministes et faciles à tester.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def inject_inflated(forecasts: pd.DataFrame, factors: dict[str, float]) -> pd.DataFrame:
    """Multiplie la prévision des articles ciblés par leur facteur (faute gonflée)."""
    out = forecasts.copy()
    factor = out["item_id"].map(factors)
    mask = factor.notna()
    out.loc[mask, "forecast"] = out.loc[mask, "forecast"] * factor[mask]
    return out


def inject_dormant(
    long: pd.DataFrame,
    items,
    window_days: int,
    last_train_day: int,
) -> pd.DataFrame:
    """Met à 0 les ventes des `window_days` derniers jours train des articles ciblés."""
    out = long.copy()
    mask = (
        out["item_id"].isin(set(items))
        & (out["split"] == "train")
        & (out["d_num"] > last_train_day - window_days)
    )
    out.loc[mask, "sales"] = 0
    return out


def spike_value(median_nonzero: float) -> float:
    """Amplitude du pic injecté : max(20 ; 20 × médiane des ventes non nulles)."""
    base = 0.0 if np.isnan(median_nonzero) else median_nonzero
    return float(max(20.0, 20.0 * base))


def inject_spike(long: pd.DataFrame, spikes: dict[str, tuple[int, float]]) -> pd.DataFrame:
    """Injecte un pic (jour, valeur) dans l'historique train des articles ciblés.

    `spikes` : item_id -> (d_num du jour, valeur). Les valeurs et jours sont
    tirés en amont (validation.py) pour garder cette fonction déterministe.
    """
    out = long.copy()
    out = out.set_index(["item_id", "d_num"])
    for item, (day, value) in spikes.items():
        if (item, day) in out.index:
            out.loc[(item, day), "sales"] = value
    return out.reset_index()
