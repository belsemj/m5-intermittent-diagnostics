"""Graphiques de segmentation : nuage ADI-CV² et barres empilées par catégorie.

Lit data/gold_segments.parquet (ou le reconstruit) et écrit figures + tables
dans reports/. Nécessite matplotlib (pip install matplotlib).

Usage : python -m src.plots
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.segmentation import (
    ADI_THRESHOLD,
    CV2_THRESHOLD,
    load_silver,
    segment_items,
    segment_shares,
)

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

# Ordre et palette constants sur toutes les figures (cahier des charges §8.3).
SEGMENT_ORDER = ["smooth", "erratic", "intermittent", "lumpy"]
SEGMENT_COLORS = {
    "smooth": "#2a9d8f",
    "erratic": "#e9c46a",
    "intermittent": "#4361ee",
    "lumpy": "#e76f51",
    "no_demand": "#9aa0a6",
}


def plot_adi_cv2_scatter(seg: pd.DataFrame, out_path: Path) -> None:
    """Nuage ADI (log) vs CV², coloré par segment, avec les lignes de seuil."""
    pts = seg[seg["segment"] != "no_demand"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for s in SEGMENT_ORDER:
        d = pts[pts["segment"] == s]
        ax.scatter(d["adi"], d["cv2"], s=8, alpha=0.4, color=SEGMENT_COLORS[s], label=s)
    ax.axvline(ADI_THRESHOLD, color="grey", linestyle="--", linewidth=1)
    ax.axhline(CV2_THRESHOLD, color="grey", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    if len(pts):
        ax.set_ylim(0, pts["cv2"].quantile(0.99))  # écrête quelques CV² extrêmes
    ax.set_xlabel("ADI (échelle log) — intervalle moyen entre deux ventes")
    ax.set_ylabel("CV² des ventes non nulles")
    ax.set_title("Nuage ADI–CV² — segmentation Syntetos-Boylan (CA_1)")
    ax.legend(title="segment", markerscale=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_segment_bars(seg: pd.DataFrame, out_path: Path) -> None:
    """Barres empilées : part des articles par segment, pour chaque catégorie."""
    shares = segment_shares(seg, by="cat_id")
    piv = shares.pivot(index="cat_id", columns="segment", values="pct_items").fillna(0)
    order = [s for s in SEGMENT_ORDER + ["no_demand"] if s in piv.columns]
    piv = piv[order]

    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = pd.Series(0.0, index=piv.index)
    for s in order:
        ax.bar(piv.index, piv[s], bottom=bottom, color=SEGMENT_COLORS[s], label=s)
        bottom = bottom + piv[s]
    ax.set_ylabel("part des articles")
    ax.set_title("Répartition des segments par catégorie")
    ax.legend(title="segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    seg = segment_items(load_silver())
    REPORTS_DIR.mkdir(exist_ok=True)

    plot_adi_cv2_scatter(seg, REPORTS_DIR / "segmentation_adi_cv2.png")
    plot_segment_bars(seg, REPORTS_DIR / "segments_par_categorie.png")

    segment_shares(seg).to_csv(REPORTS_DIR / "segment_shares_global.csv", index=False)
    segment_shares(seg, by="cat_id").to_csv(
        REPORTS_DIR / "segment_shares_categorie.csv", index=False
    )
    segment_shares(seg, by="dept_id").to_csv(
        REPORTS_DIR / "segment_shares_departement.csv", index=False
    )

    print("Écrit dans reports/ :")
    print("  figures : segmentation_adi_cv2.png, segments_par_categorie.png")
    print("  tables  : segment_shares_global.csv, _categorie.csv, _departement.csv")


if __name__ == "__main__":
    main()
