"""Moteur de diagnostic : applique R1 -> R3 -> R2 aux prévisions (cahier §6.2).

Produit la table gold_diagnostics (un enregistrement par règle déclenchée),
avec distinction cause primaire / secondaire, preuves JSON, impact en unités et
sévérité par terciles. Ordre d'évaluation = priorité : la première règle
déclenchée est la cause primaire, les suivantes des drapeaux secondaires.
Tester R3 avant R2 attribue la bonne cause (un pic non traité provoque souvent
une demande gonflée). Ne dépend que de pandas / numpy.

Usage :
    python -m src.diagnostics.engine
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import config_hash, load_thresholds
from src.diagnostics.rules import rule_dormant, rule_inflated, rule_spike
from src.prep import DATA_DIR, LAST_TRAIN_DAY

GOLD_DIAGNOSTICS_COLS = [
    "item_id", "origin", "model", "rule_id", "is_primary",
    "evidence", "impact_units", "severity", "run_ts", "config_hash",
]
SEVERITY_LABELS = ["faible", "moyenne", "élevée"]


def forecast_sums(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Σ prévision sur l'horizon, par article × modèle."""
    return (
        forecasts.groupby(["item_id", "model"], observed=True)["forecast"]
        .sum()
        .rename("sum_forecast")
        .reset_index()
    )


def impact_table(forecasts: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Impact = Σ |prévision - réel| sur l'horizon, par article × modèle."""
    actual = long.loc[long["split"] == "test", ["item_id", "d_num", "sales"]].rename(
        columns={"sales": "actual"}
    )
    m = forecasts.merge(actual, on=["item_id", "d_num"], how="left")
    m["actual"] = m["actual"].fillna(0.0)
    m["abs_err"] = (m["forecast"] - m["actual"]).abs()
    return (
        m.groupby(["item_id", "model"], observed=True)["abs_err"]
        .sum()
        .rename("impact_units")
        .reset_index()
    )


def item_features(
    long: pd.DataFrame, cfg: dict, last_train_day: int = LAST_TRAIN_DAY
) -> pd.DataFrame:
    """Features d'historique par article (indépendantes du modèle).

    - sales_last_window : ventes cumulées sur la fenêtre R1 (dormance).
    - rate_recent       : rythme quotidien moyen sur la fenêtre R2.
    - r3_triggered / r3_evidence : évaluation du pic non traité (R3), qui ne
      dépend que de l'historique.
    """
    r1w = cfg["r1_dormant"]["window_days"]
    r2 = cfg["r2_inflated"]
    r3 = cfg["r3_spike"]

    train = long.loc[long["split"] == "train", ["item_id", "d_num", "sales"]]

    r1_recent = train[train["d_num"] > last_train_day - r1w]
    sales_last_window = (
        r1_recent.groupby("item_id", observed=True)["sales"].sum().rename("sales_last_window")
    )
    r2_recent = train[train["d_num"] > last_train_day - r2["trailing_days"]]
    rate_recent = (
        r2_recent.groupby("item_id", observed=True)["sales"].mean().rename("rate_recent")
    )

    lookback = r3["lookback_days"]
    pct = r3["ref_percentile"]
    r3_rows = []
    for item, g in train.sort_values("d_num").groupby("item_id", observed=True):
        s = g["sales"].to_numpy(dtype=float)
        window = s[-lookback:]
        prior_nz = s[:-lookback][s[:-lookback] > 0]
        ref_p90 = float(np.percentile(prior_nz, pct)) if prior_nz.size else 0.0
        trig, ev = rule_spike(window, ref_p90, r3["multiplier"], r3["min_units"])
        r3_rows.append((item, trig, json.dumps(ev)))
    r3_df = pd.DataFrame(r3_rows, columns=["item_id", "r3_triggered", "r3_evidence"])

    feats = (
        r3_df.merge(sales_last_window, on="item_id", how="left")
        .merge(rate_recent, on="item_id", how="left")
    )
    feats[["sales_last_window", "rate_recent"]] = feats[
        ["sales_last_window", "rate_recent"]
    ].fillna(0.0)
    return feats


def severity_terciles(impact: pd.Series) -> pd.Series:
    """Sévérité par terciles de l'impact (faible / moyenne / élevée)."""
    n = len(impact)
    if n == 0:
        return pd.Series([], dtype="object")
    if n < 3:
        return pd.Series([SEVERITY_LABELS[-1]] * n, index=impact.index)
    ranks = impact.rank(method="first")
    return pd.qcut(ranks, 3, labels=SEVERITY_LABELS)


def audit(
    forecasts: pd.DataFrame,
    long: pd.DataFrame,
    cfg: dict | None = None,
    last_train_day: int = LAST_TRAIN_DAY,
    run_ts: str | None = None,
) -> pd.DataFrame:
    """Audite les prévisions et renvoie gold_diagnostics (une ligne par règle déclenchée)."""
    cfg = cfg or load_thresholds()
    run_ts = run_ts or datetime.now(UTC).isoformat(timespec="seconds")
    chash = config_hash()

    df = (
        forecast_sums(forecasts)
        .merge(item_features(long, cfg, last_train_day), on="item_id", how="left")
        .merge(impact_table(forecasts, long), on=["item_id", "model"], how="left")
    )
    df[["sales_last_window", "rate_recent", "impact_units"]] = df[
        ["sales_last_window", "rate_recent", "impact_units"]
    ].fillna(0.0)

    r1c = cfg["r1_dormant"]
    r2c = cfg["r2_inflated"]
    rows = []
    for rec in df.itertuples(index=False):
        triggered: list[tuple[str, str]] = []
        t1, e1 = rule_dormant(
            rec.sales_last_window, rec.sum_forecast,
            r1c["window_days"], r1c["min_forecast_units"],
        )
        if t1:
            triggered.append(("R1", json.dumps(e1)))
        if rec.r3_triggered:
            triggered.append(("R3", rec.r3_evidence))
        t2, e2 = rule_inflated(
            rec.rate_recent, rec.sum_forecast,
            r2c["ratio"], r2c["min_excess_units"], r2c["horizon"],
        )
        if t2:
            triggered.append(("R2", json.dumps(e2)))

        for i, (rule_id, evidence) in enumerate(triggered):
            rows.append(
                {
                    "item_id": rec.item_id,
                    "origin": last_train_day,
                    "model": rec.model,
                    "rule_id": rule_id,
                    "is_primary": i == 0,
                    "evidence": evidence,
                    "impact_units": round(float(rec.impact_units), 4),
                }
            )

    if not rows:
        return pd.DataFrame(columns=GOLD_DIAGNOSTICS_COLS)
    out = pd.DataFrame(rows)
    out["severity"] = severity_terciles(out["impact_units"])
    out["run_ts"] = run_ts
    out["config_hash"] = chash
    return out[GOLD_DIAGNOSTICS_COLS].sort_values(
        ["impact_units", "item_id"], ascending=[False, True]
    ).reset_index(drop=True)


def main() -> None:
    from src.metrics import load_forecasts
    from src.segmentation import load_silver

    long = load_silver()
    forecasts = load_forecasts()
    diag = audit(forecasts, long)

    out = Path(DATA_DIR) / "gold_diagnostics.parquet"
    diag.to_parquet(out, index=False)
    reports = Path(DATA_DIR).parent / "reports"
    reports.mkdir(exist_ok=True)
    diag.head(50).to_csv(reports / "diagnostics_top50.csv", index=False)

    print(f"{len(diag)} diagnostics déclenchés ({diag['item_id'].nunique()} articles concernés)\n")
    if not diag.empty:
        print("Par règle (total / causes primaires) :")
        for rid in ("R1", "R3", "R2"):
            blk = diag[diag["rule_id"] == rid]
            n_prim = int(blk["is_primary"].sum())
            print(f"  {rid}: {len(blk):>6} total | {n_prim:>6} primaires")
        prim = diag[diag["is_primary"]]
        print("\nTop 5 causes primaires par impact :")
        for _, r in prim.head(5).iterrows():
            print(
                f"  {r['item_id']:<16} {r['model']:<14} {r['rule_id']} "
                f"| impact {r['impact_units']:.1f} | {r['severity']}"
            )
    print(f"\nécrit -> {out}")


if __name__ == "__main__":
    main()
