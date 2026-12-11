"""Segmentation Syntetos-Boylan des articles (sur la période d'apprentissage).

Pour chaque article, sur les jours *train* uniquement :
  ADI = nombre de jours / nombre de jours avec vente
  CV² = (écart-type / moyenne)² des ventes non nulles   (écart-type population, ddof=0)

Classification :
            CV² < 0.49        CV² >= 0.49
  ADI<1.32  smooth            erratic
  ADI>=1.32 intermittent      lumpy

Cas particuliers : articles jamais vendus en train -> no_demand ;
séries courtes (< 365 jours actifs) signalées par un drapeau `short_series`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.prep import DATA_DIR, build

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49
SHORT_SERIES_DAYS = 365
SEGMENTS = ("smooth", "erratic", "intermittent", "lumpy", "no_demand")


def classify(adi: float, cv2: float) -> str:
    """Attribue un segment à partir de l'ADI et du CV²."""
    if np.isnan(adi):                       # jamais vendu en apprentissage
        return "no_demand"
    if adi < ADI_THRESHOLD:
        return "smooth" if cv2 < CV2_THRESHOLD else "erratic"
    return "intermittent" if cv2 < CV2_THRESHOLD else "lumpy"


def segment_items(long: pd.DataFrame) -> pd.DataFrame:
    """Calcule ADI, CV² et le segment par article (table gold_segments)."""
    train = long.loc[
        long["split"] == "train",
        ["item_id", "dept_id", "cat_id", "store_id", "sales"],
    ]
    grp = train.groupby("item_id", observed=True)
    meta = grp[["dept_id", "cat_id", "store_id"]].first()
    n_days = grp.size().rename("n_days")
    volume = grp["sales"].sum().rename("train_volume")

    nz = train[train["sales"] > 0]
    nzg = nz.groupby("item_id", observed=True)["sales"]
    n_pos = nzg.size().rename("n_pos")
    mean_nz = nzg.mean().rename("mean_nz")
    std_nz = nzg.std(ddof=0).rename("std_nz")   # ddof=0 -> 0 (et non NaN) pour 1 seule vente

    seg = pd.concat([meta, n_days, volume], axis=1).join([n_pos, mean_nz, std_nz])
    seg["n_pos"] = seg["n_pos"].fillna(0).astype("int32")
    seg["adi"] = seg["n_days"] / seg["n_pos"].replace(0, np.nan)
    seg["cv2"] = (seg["std_nz"] / seg["mean_nz"]) ** 2
    seg["segment"] = [classify(a, c) for a, c in zip(seg["adi"], seg["cv2"], strict=True)]
    seg["short_series"] = seg["n_days"] < SHORT_SERIES_DAYS
    return seg.drop(columns=["mean_nz", "std_nz"]).reset_index()


def segment_shares(seg: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Part d'articles et de volume par segment, globalement ou par `by` (cat_id/dept_id)."""
    keys = ["segment"] if by is None else [by, "segment"]
    agg = (
        seg.groupby(keys, observed=True)
        .agg(n_items=("item_id", "size"), volume=("train_volume", "sum"))
        .reset_index()
    )
    if by is None:
        agg["pct_items"] = agg["n_items"] / agg["n_items"].sum()
        agg["pct_volume"] = agg["volume"] / agg["volume"].sum()
    else:
        denom_i = agg.groupby(by, observed=True)["n_items"].transform("sum")
        denom_v = agg.groupby(by, observed=True)["volume"].transform("sum")
        agg["pct_items"] = agg["n_items"] / denom_i
        agg["pct_volume"] = agg["volume"] / denom_v
    return agg


def intermittency_by_category(seg: pd.DataFrame) -> pd.DataFrame:
    """Mesure l'intermittence par catégorie (test de l'hypothèse HOBBIES vs FOODS)."""
    s = seg.copy()
    s["is_intermittent"] = s["segment"].isin(["intermittent", "lumpy"])
    return s.groupby("cat_id", observed=True).agg(
        n_items=("item_id", "size"),
        pct_intermittent=("is_intermittent", "mean"),
        adi_median=("adi", "median"),
    )


def load_silver(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Lit silver_sales_long.parquet s'il existe, sinon reconstruit depuis les CSV."""
    p = Path(data_dir) / "silver_sales_long.parquet"
    return pd.read_parquet(p) if p.exists() else build(data_dir)


def main() -> None:
    long = load_silver()
    seg = segment_items(long)
    out = DATA_DIR / "gold_segments.parquet"
    seg.to_parquet(out, index=False)

    print(f"{len(seg)} articles segmentés.\n")
    shares = segment_shares(seg).sort_values("pct_items", ascending=False)
    print("Part par segment (articles / volume) :")
    for _, r in shares.iterrows():
        print(f"  {r['segment']:<13} {r['pct_items']:>6.1%} art. | {r['pct_volume']:>6.1%} vol.")
    print(f"\nSéries courtes (<365 j) : {int(seg['short_series'].sum())} articles")
    print("\nIntermittence par catégorie (hypothèse HOBBIES > FOODS) :")
    cat = intermittency_by_category(seg)
    for c, r in cat.iterrows():
        pct, med = r["pct_intermittent"], r["adi_median"]
        print(f"  {c:<10} {pct:>6.1%} interm.+lumpy | ADI med. {med:.2f}")
    print(f"\nécrit -> {out}")


if __name__ == "__main__":
    main()
