"""Règles de diagnostic des prévisions défaillantes (cahier des charges §6).

Trois règles, évaluées dans l'ordre R1 -> R3 -> R2 (cf. engine.audit) :
  R1 dormant  : prévision positive pour un article qui ne se vend plus.
  R3 spike    : un pic non nettoyé dans l'historique contamine la prévision.
  R2 inflated : prévision très supérieure au rythme récent.

Chaque règle est une fonction pure (features -> (déclenchée, preuves)), donc
testable sans données réelles. Les seuils viennent de config/thresholds.yaml :
aucun seuil n'est codé en dur ici.
"""
from __future__ import annotations

import numpy as np


def rule_dormant(
    sales_last_window: float,
    sum_forecast: float,
    window_days: int,
    min_forecast_units: float,
) -> tuple[bool, dict]:
    """R1 — Article dormant.

    Déclenchée si aucune vente sur la fenêtre récente (window_days) alors que la
    prévision cumulée sur l'horizon dépasse min_forecast_units.
    """
    triggered = (sales_last_window == 0) and (sum_forecast > min_forecast_units)
    evidence = {
        "sales_last_window": float(sales_last_window),
        "window_days": int(window_days),
        "sum_forecast_28d": round(float(sum_forecast), 4),
    }
    return bool(triggered), evidence


def rule_spike(
    window_sales,
    ref_p90: float,
    multiplier: float,
    min_units: float,
) -> tuple[bool, dict]:
    """R3 — Pic non traité.

    Déclenchée si un jour de la fenêtre récente dépasse multiplier × P90 des
    ventes non nulles antérieures ET atteint au moins min_units unités.
    """
    window = np.asarray(window_sales, dtype=float)
    threshold = multiplier * ref_p90
    if window.size == 0:
        peak, peak_offset = 0.0, -1
    else:
        peak_offset = int(np.argmax(window))
        peak = float(window[peak_offset])
    triggered = (peak > threshold) and (peak >= min_units)
    evidence = {
        "peak_value": round(peak, 4),
        "ref_p90": round(float(ref_p90), 4),
        "threshold": round(float(threshold), 4),
        "peak_offset": peak_offset,   # position dans la fenêtre (0 = plus ancien)
    }
    return bool(triggered), evidence


def rule_inflated(
    rate_recent: float,
    sum_forecast: float,
    ratio: float,
    min_excess_units: float,
    horizon: int,
) -> tuple[bool, dict]:
    """R2 — Demande gonflée.

    Déclenchée si Σ prévision dépasse ratio × max(rythme récent × horizon ; 1)
    avec un excès d'au moins min_excess_units unités au-dessus du rythme récent.
    """
    baseline = rate_recent * horizon
    threshold = ratio * max(baseline, 1.0)
    excess = sum_forecast - baseline
    triggered = (sum_forecast > threshold) and (excess >= min_excess_units)
    evidence = {
        "rate_recent": round(float(rate_recent), 6),
        "baseline_horizon": round(float(baseline), 4),
        "sum_forecast_28d": round(float(sum_forecast), 4),
        "threshold": round(float(threshold), 4),
        "excess_units": round(float(excess), 4),
    }
    return bool(triggered), evidence
