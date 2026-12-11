"""Évaluation des prévisions sur la fenêtre de test (28 jours), par segment.

Métriques (cahier des charges §5.3) :
  - MAE   : moyenne des |prévision - réel|.
  - MASE  : MAE de test / échelle de l'article, l'échelle étant la MAE du naïf
            à un pas sur le train. Les articles à échelle nulle sont exclus.
  - Biais : Σ(prévision - réel) / Σ réel, calculé PAR SEGMENT (jamais article
            par article).
  - Erreur cumulée sur 28 jours : Σ prévision - Σ réel, par article.

Sortie : table gold_metrics (une ligne par modèle × segment). Ce module ne
dépend que de pandas / numpy (pas de statsforecast), donc ses tests tournent
sur la CI légère.

Usage :
    python -m src.metrics
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.prep import DATA_DIR
from src.segmentation import load_silver, segment_items

REPORTS_DIR = Path(DATA_DIR).parent / "reports"

GOLD_METRICS_COLS = [
    "model", "segment", "n_items", "mae", "mase", "bias", "cum_error_abs_mean"
]


def naive_scale(long: pd.DataFrame) -> pd.Series:
    """Échelle du MASE : MAE du naïf à un pas sur le train, par article.

    scale = moyenne de |y_t - y_{t-1}| sur les jours train (ordonnés). Un
    article à série constante (jamais vendu, ou plat) a une échelle de 0 et
    sera exclu du MASE.
    """
    train = long.loc[long["split"] == "train", ["item_id", "d_num", "sales"]]
    train = train.sort_values(["item_id", "d_num"])
    diff = train.groupby("item_id", observed=True)["sales"].diff().abs()
    return diff.groupby(train["item_id"], observed=True).mean().rename("scale")


def test_actuals(long: pd.DataFrame) -> pd.DataFrame:
    """Ventes réelles sur la fenêtre de test : item_id, d_num, actual."""
    cols = ["item_id", "d_num", "sales"]
    out = long.loc[long["split"] == "test", cols].rename(columns={"sales": "actual"})
    return out.reset_index(drop=True)


def per_item_metrics(
    forecasts: pd.DataFrame, long: pd.DataFrame, segments: pd.DataFrame
) -> pd.DataFrame:
    """MAE, MASE et erreur cumulée 28 j par article × modèle (avec segment)."""
    actual = test_actuals(long)
    m = forecasts.merge(actual, on=["item_id", "d_num"], how="left")
    m["actual"] = m["actual"].fillna(0.0)
    m["abs_err"] = (m["forecast"] - m["actual"]).abs()

    agg = (
        m.groupby(["item_id", "model"], observed=True)
        .agg(mae=("abs_err", "mean"), sum_fc=("forecast", "sum"), sum_act=("actual", "sum"))
        .reset_index()
    )
    agg["cum_error"] = agg["sum_fc"] - agg["sum_act"]        # erreur cumulée 28 j

    scale = naive_scale(long)
    agg = agg.merge(scale, on="item_id", how="left")
    agg["mase"] = agg["mae"] / agg["scale"].replace(0, np.nan)   # échelle nulle -> exclu

    seg = segments[["item_id", "segment"]]
    return agg.merge(seg, on="item_id", how="left")


def gold_metrics(
    forecasts: pd.DataFrame, long: pd.DataFrame, segments: pd.DataFrame
) -> pd.DataFrame:
    """Table gold_metrics : MAE, MASE, biais, erreur cumulée par modèle × segment.

    MAE et biais sont calculés sur l'ensemble des couples article-jour du
    segment (le biais au niveau segment, comme exigé). MASE et erreur cumulée
    sont agrégés à partir des valeurs par article.
    """
    actual = test_actuals(long)
    seg = segments[["item_id", "segment"]]
    m = (
        forecasts.merge(actual, on=["item_id", "d_num"], how="left")
        .assign(actual=lambda d: d["actual"].fillna(0.0))
        .merge(seg, on="item_id", how="left")
    )
    m["err"] = m["forecast"] - m["actual"]
    m["abs_err"] = m["err"].abs()

    level = (
        m.groupby(["model", "segment"], observed=True)
        .agg(mae=("abs_err", "mean"), sum_err=("err", "sum"), sum_act=("actual", "sum"))
        .reset_index()
    )
    level["bias"] = level["sum_err"] / level["sum_act"].replace(0, np.nan)

    pim = per_item_metrics(forecasts, long, segments)
    by_item = (
        pim.groupby(["model", "segment"], observed=True)
        .agg(
            n_items=("item_id", "size"),
            mase=("mase", "mean"),
            cum_error_abs_mean=("cum_error", lambda s: s.abs().mean()),
        )
        .reset_index()
    )

    out = level.merge(by_item, on=["model", "segment"], how="outer")
    return out[GOLD_METRICS_COLS].sort_values(["segment", "mae"]).reset_index(drop=True)


def mae_trap(gm: pd.DataFrame, segments=("intermittent", "lumpy")) -> pd.DataFrame:
    """Démonstration du piège MAE : sur les segments intermittents, la prévision
    nulle est compétitive en MAE alors que son biais vaut -100 %.
    """
    sub = gm[gm["segment"].isin(segments)].copy()
    sub["mae_rank"] = sub.groupby("segment", observed=True)["mae"].rank(method="min")
    return sub.sort_values(["segment", "mae"]).reset_index(drop=True)


def load_forecasts(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Lit gold_forecasts.parquet."""
    return pd.read_parquet(Path(data_dir) / "gold_forecasts.parquet")


def main() -> None:
    long = load_silver()
    forecasts = load_forecasts()

    seg_path = Path(DATA_DIR) / "gold_segments.parquet"
    segments = pd.read_parquet(seg_path) if seg_path.exists() else segment_items(long)

    gm = gold_metrics(forecasts, long, segments)
    out = Path(DATA_DIR) / "gold_metrics.parquet"
    gm.to_parquet(out, index=False)

    # Tableau 2 (livrable L4) versionné dans reports/ (cf. !reports/*.csv).
    REPORTS_DIR.mkdir(exist_ok=True)
    gm.round(6).to_csv(REPORTS_DIR / "metrics_by_segment.csv", index=False)

    print("gold_metrics (MAE / MASE / biais par modèle × segment) :\n")
    for segment in [s for s in ("smooth", "erratic", "intermittent", "lumpy", "no_demand")
                    if s in set(gm["segment"])]:
        print(f"[{segment}]")
        block = gm[gm["segment"] == segment].sort_values("mae")
        for _, r in block.iterrows():
            bias = "n/a" if pd.isna(r["bias"]) else f"{r['bias']:+.0%}"
            mase = "n/a" if pd.isna(r["mase"]) else f"{r['mase']:.3f}"
            print(f"  {r['model']:<14} MAE {r['mae']:.4f} | MASE {mase:>6} | biais {bias:>6}")
        print()

    print("Démonstration du piège MAE (segments intermittent + lumpy) :")
    trap = mae_trap(gm)
    for segment in ("intermittent", "lumpy"):
        blk = trap[trap["segment"] == segment]
        if blk.empty:
            continue
        best = blk.iloc[0]
        zero = blk[blk["model"] == "Zero"]
        if not zero.empty:
            z = zero.iloc[0]
            print(
                f"  {segment}: meilleur MAE = {best['model']} ({best['mae']:.4f}) ; "
                f"Zero MAE {z['mae']:.4f} (rang {int(z['mae_rank'])}) mais biais {z['bias']:+.0%}"
            )
    print(f"\nécrit -> {out}")


if __name__ == "__main__":
    main()
