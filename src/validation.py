"""Validation du moteur de diagnostic par injection de fautes (cahier §6.5).

Trois groupes disjoints de 10 % des articles (graine fixe) reçoivent chacun une
faute (gonflée -> R2, dormant -> R1, pic -> R3) ; ~70 % restent intacts et
servent à mesurer les faux positifs. On ré-audite les prévisions contaminées et
on compare la cause primaire détectée à la faute injectée.

Mesures : précision, rappel, F1 par règle ; taux de faux positifs ; rappel par
tranche d'amplitude pour R2 ; matrice de confusion. Les seuils vivant dans
thresholds.yaml sont fixés a priori (non ajustés sur les données) : toute graine
tenue à l'écart est donc une évaluation honnête. Les résultats sont rapportés
tels quels (§6.5).

Le ré-entraînement des articles « pic » passe par build_forecasts (statsforecast,
importé en différé) ; le reste ne dépend que de pandas / numpy.

Usage :
    python -m src.validation
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_thresholds
from src.diagnostics.engine import audit
from src.injectors import inject_dormant, inject_inflated, inject_spike, spike_value
from src.prep import DATA_DIR, LAST_TRAIN_DAY

DEFAULT_MODEL = "CrostonSBA"       # prévision auditée (référence intermittente solide)
DEFAULT_SEED = 7                   # graine d'évaluation
HORIZON = 28
RULE_OF_FAULT = {"inflated": "R2", "dormant": "R1", "spike": "R3"}
AMPLITUDE_BINS = [1.5, 3.0, 5.0, 10.0]
AMPLITUDE_LABELS = ["1.5-3", "3-5", "5-10"]


def assign_faults(items, seed: int, fault_frac: float = 0.1) -> pd.Series:
    """Répartit les articles : 3 groupes disjoints (fault_frac chacun) + intacts."""
    rng = np.random.default_rng(seed)
    items = np.array(sorted(items))
    perm = rng.permutation(len(items))
    n = int(len(items) * fault_frac)
    labels = np.array(["none"] * len(items), dtype=object)
    labels[perm[:n]] = "inflated"
    labels[perm[n : 2 * n]] = "dormant"
    labels[perm[2 * n : 3 * n]] = "spike"
    return pd.Series(labels, index=items, name="injected_fault")


def draw_injection_params(
    long: pd.DataFrame, fault_map: pd.Series, cfg: dict, last_train_day: int, seed: int
) -> tuple[dict, dict]:
    """Tire les facteurs (gonflée) et les pics (jour, valeur) de façon reproductible."""
    rng = np.random.default_rng(seed + 1)
    inflated = fault_map.index[fault_map == "inflated"]
    factors = {item: float(rng.uniform(1.5, 10.0)) for item in inflated}

    spike_items = fault_map.index[fault_map == "spike"]
    lookback = cfg["r3_spike"]["lookback_days"]
    train = long[long["split"] == "train"]
    med = train[train["sales"] > 0].groupby("item_id", observed=True)["sales"].median()
    spikes = {}
    for item in spike_items:
        day = int(rng.integers(last_train_day - lookback + 1, last_train_day + 1))
        spikes[item] = (day, spike_value(float(med.get(item, np.nan))))
    return factors, spikes


def _re_forecast_spike(faulty_long, spike_items, model, last_train_day, horizon):
    """Ré-entraîne le modèle sur l'historique contaminé pour les articles « pic »."""
    from src.models import build_forecasts

    sub = faulty_long[faulty_long["item_id"].isin(set(spike_items))]
    fc = build_forecasts(sub, horizon=horizon, last_train_day=last_train_day)
    return fc.loc[fc["model"] == model, ["item_id", "model", "d_num", "forecast"]]


def build_faulty(
    long, base_forecasts, fault_map, factors, spikes, model, cfg, last_train_day, horizon
):
    """Construit l'historique et les prévisions contaminés pour les 3 fautes."""
    dormant_items = fault_map.index[fault_map == "dormant"]
    spike_items = fault_map.index[fault_map == "spike"]

    faulty_long = inject_dormant(
        long, dormant_items, cfg["r1_dormant"]["window_days"], last_train_day
    )
    faulty_long = inject_spike(faulty_long, spikes)

    faulty_fc = inject_inflated(base_forecasts, factors)
    if len(spike_items):
        new_fc = _re_forecast_spike(faulty_long, spike_items, model, last_train_day, horizon)
        faulty_fc = faulty_fc[~faulty_fc["item_id"].isin(set(spike_items))]
        faulty_fc = pd.concat([faulty_fc, new_fc], ignore_index=True)
    return faulty_long, faulty_fc


def _f1(precision: float, recall: float) -> float:
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        return float("nan")
    return 2 * precision * recall / (precision + recall)


def evaluate(fault_map, diag, factors, seed, run_ts=None):
    """Compare causes injectées et détectées ; renvoie (per_item, métriques, fp_rate)."""
    run_ts = run_ts or datetime.now(UTC).isoformat(timespec="seconds")
    if diag.empty:
        primary = pd.Series(dtype=object)
    else:
        prim = diag[diag["is_primary"]]
        primary = prim.set_index("item_id")["rule_id"]
    detected = fault_map.index.to_series().map(primary).fillna("none")
    injected_rule = fault_map.map(lambda f: RULE_OF_FAULT.get(f, "none"))

    per_item = pd.DataFrame(
        {
            "item_id": list(fault_map.index),
            "injected_fault": fault_map.to_numpy(),
            "injected_rule": injected_rule.to_numpy(),
            "amplitude": [round(factors.get(i, np.nan), 4) for i in fault_map.index],
            "detected_primary": detected.to_numpy(),
        }
    )
    per_item["matched"] = per_item["injected_rule"] == per_item["detected_primary"]
    per_item["seed"] = seed
    per_item["run_ts"] = run_ts

    rows = []
    for fault, rule in RULE_OF_FAULT.items():
        exp = per_item["injected_rule"] == rule
        pred = per_item["detected_primary"] == rule
        tp = int((exp & pred).sum())
        fp = int((~exp & pred).sum())
        fn = int((exp & ~pred).sum())
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        rows.append(
            {
                "rule": rule, "fault": fault, "support": int(exp.sum()),
                "tp": tp, "fp": fp, "fn": fn,
                "precision": prec, "recall": rec, "f1": _f1(prec, rec),
            }
        )
    metrics = pd.DataFrame(rows)

    intact = per_item[per_item["injected_fault"] == "none"]
    fp_rate = float((intact["detected_primary"] != "none").mean()) if len(intact) else float("nan")
    return per_item, metrics, fp_rate


def r2_recall_by_band(per_item: pd.DataFrame) -> pd.DataFrame:
    """Rappel de R2 par tranche d'amplitude du facteur de gonflement."""
    inf = per_item[per_item["injected_fault"] == "inflated"].copy()
    inf["band"] = pd.cut(
        inf["amplitude"], AMPLITUDE_BINS, labels=AMPLITUDE_LABELS, right=False
    )
    g = inf.groupby("band", observed=True).agg(
        n=("item_id", "size"),
        detected=("detected_primary", lambda s: int((s == "R2").sum())),
    )
    g["recall"] = g["detected"] / g["n"]
    return g.reset_index()


def confusion(per_item: pd.DataFrame) -> pd.DataFrame:
    """Matrice de confusion : cause injectée × cause primaire détectée."""
    return pd.crosstab(per_item["injected_rule"], per_item["detected_primary"])


def run_validation(
    long, forecasts, model=DEFAULT_MODEL, seed=DEFAULT_SEED, cfg=None,
    last_train_day=LAST_TRAIN_DAY, horizon=HORIZON,
):
    """Pipeline complet : répartition, injection, ré-audit, évaluation."""
    cfg = cfg or load_thresholds()
    base = forecasts.loc[
        forecasts["model"] == model, ["item_id", "model", "d_num", "forecast"]
    ].copy()
    fault_map = assign_faults(base["item_id"].unique(), seed)
    factors, spikes = draw_injection_params(long, fault_map, cfg, last_train_day, seed)
    faulty_long, faulty_fc = build_faulty(
        long, base, fault_map, factors, spikes, model, cfg, last_train_day, horizon
    )
    diag = audit(faulty_fc, faulty_long, cfg=cfg, last_train_day=last_train_day)
    return evaluate(fault_map, diag, factors, seed)


def main() -> None:
    from src.metrics import load_forecasts
    from src.segmentation import load_silver

    long = load_silver()
    forecasts = load_forecasts()
    per_item, metrics, fp_rate = run_validation(long, forecasts)

    out = Path(DATA_DIR) / "gold_fault_injection.parquet"
    per_item.to_parquet(out, index=False)
    reports = Path(DATA_DIR).parent / "reports"
    reports.mkdir(exist_ok=True)
    metrics.round(4).to_csv(reports / "validation_metrics.csv", index=False)

    print(f"Validation (modèle {DEFAULT_MODEL}, graine {DEFAULT_SEED}) :\n")
    print("Métriques par règle :")
    for _, r in metrics.iterrows():
        print(
            f"  {r['rule']} ({r['fault']:<9}) support {int(r['support']):>4} | "
            f"P {r['precision']:.2f} | R {r['recall']:.2f} | F1 {r['f1']:.2f}"
        )
    print(f"\nTaux de faux positifs sur les articles intacts : {fp_rate:.1%}")
    print("\nRappel de R2 par tranche d'amplitude :")
    for _, r in r2_recall_by_band(per_item).iterrows():
        print(f"  ×{r['band']:<6} n={int(r['n']):>4} | rappel {r['recall']:.2f}")
    print("\nMatrice de confusion (injecté × détecté) :")
    print(confusion(per_item).to_string())
    print(f"\nécrit -> {out}")


if __name__ == "__main__":
    main()
