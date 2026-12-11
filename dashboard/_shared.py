"""Chargement des données et briques de visualisation du tableau de bord.

Lit les tables gold parquet produites par le pipeline pandas (dossier data/).
Palette et ordres fixes (cahier §8.3) : ordre de segments constant, couleurs
cohérentes sur toutes les pages, échelle log pour l'ADI.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Ordres et couleurs fixes (palette data-viz validée)
SEGMENT_ORDER = ["smooth", "erratic", "intermittent", "lumpy", "no_demand"]
SEGMENT_COLORS = {
    "smooth": "#257de0", "erratic": "#f47230", "intermittent": "#00b894",
    "lumpy": "#ee7fac", "no_demand": "#9c9c9c",
}
MODEL_ORDER = ["Zero", "Naive", "SeasonalNaive", "WindowAverage",
               "CrostonClassic", "CrostonSBA", "TSB"]
RULE_LABELS = {"R1": "R1 — Dormant", "R2": "R2 — Gonflé", "R3": "R3 — Pic"}
RULE_COLORS = {"R1": "#f2a600", "R2": "#ec4647", "R3": "#6a4ce2"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
REFERENCE_MODEL = "CrostonSBA"

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49


def _read(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        st.error(f"Fichier manquant : `data/{name}`. Lance d'abord le pipeline pandas "
                 f"(`python -m src.prep`, `segmentation`, `models`, `metrics`, "
                 f"`diagnostics.engine`).")
        st.stop()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_segments() -> pd.DataFrame:
    return _read("gold_segments.parquet")


@st.cache_data(show_spinner=False)
def load_metrics() -> pd.DataFrame:
    return _read("gold_metrics.parquet")


@st.cache_data(show_spinner=False)
def load_diagnostics() -> pd.DataFrame:
    return _read("gold_diagnostics.parquet")


@st.cache_data(show_spinner=False)
def load_forecasts() -> pd.DataFrame:
    return _read("gold_forecasts.parquet")


@st.cache_data(show_spinner=False)
def load_silver(columns: list[str] | None = None) -> pd.DataFrame:
    path = DATA_DIR / "silver_sales_long.parquet"
    if not path.exists():
        st.error("Fichier manquant : `data/silver_sales_long.parquet` "
                 "(lance `python -m src.prep`).")
        st.stop()
    return pd.read_parquet(path, columns=columns)


def _layout(fig: go.Figure, title: str, xtitle: str = "", ytitle: str = "") -> go.Figure:
    """Mise en forme commune : titre qui énonce la conclusion, axes étiquetés, grille discrète."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK)),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK2),
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=60, r=30, t=60, b=50), legend=dict(title=""),
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zeroline=False, color=INK2)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False, color=INK2)
    return fig


def fig_segment_bars(segments: pd.DataFrame) -> go.Figure:
    counts = segments["segment"].value_counts().reindex(SEGMENT_ORDER).dropna()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=[SEGMENT_COLORS[s] for s in counts.index],
        text=counts.values, textposition="outside",
    ))
    return _layout(fig, "La demande est majoritairement intermittente",
                   "Segment", "Nombre d'articles")


def fig_adi_cv2(segments: pd.DataFrame) -> go.Figure:
    s = segments.dropna(subset=["adi", "cv2"])
    fig = go.Figure()
    for seg in SEGMENT_ORDER:
        d = s[s["segment"] == seg]
        if d.empty:
            continue
        fig.add_trace(go.Scattergl(
            x=d["adi"], y=d["cv2"], mode="markers", name=seg,
            marker=dict(color=SEGMENT_COLORS[seg], size=5, opacity=0.6,
                        line=dict(width=0.5, color="white")),
        ))
    fig.add_vline(x=ADI_THRESHOLD, line=dict(color=INK2, dash="dash", width=1))
    fig.add_hline(y=CV2_THRESHOLD, line=dict(color=INK2, dash="dash", width=1))
    fig = _layout(fig, "Classification Syntetos-Boylan (seuils ADI 1,32 / CV² 0,49)",
                  "ADI (échelle log)", "CV²")
    fig.update_xaxes(type="log")
    return fig


def fig_intermittency_by_cat(segments: pd.DataFrame) -> go.Figure:
    s = segments.copy()
    s["is_interm"] = s["segment"].isin(["intermittent", "lumpy"])
    g = (s.groupby("cat_id")["is_interm"].mean() * 100).sort_values(ascending=True)
    fig = go.Figure(go.Bar(
        x=g.values, y=g.index, orientation="h", marker_color="#00b894",
        text=[f"{v:.1f}%" for v in g.values], textposition="outside",
    ))
    return _layout(fig, "HOBBIES est la catégorie la plus intermittente",
                   "% d'articles intermittents + lumpy", "Catégorie")


def fig_mase_by_model(metrics: pd.DataFrame, segment: str) -> go.Figure:
    d = metrics[metrics["segment"] == segment].sort_values("mae")
    colors = ["#ec4647" if m == "Zero" else "#257de0" for m in d["model"]]
    fig = go.Figure(go.Bar(
        x=d["mae"], y=d["model"], orientation="h", marker_color=colors,
        text=[f"{v:.3f}" for v in d["mae"]], textposition="outside",
        customdata=d[["mase", "bias"]].to_numpy(),
        hovertemplate="%{y}<br>MAE %{x:.3f}<br>MASE %{customdata[0]:.3f}"
                      "<br>biais %{customdata[1]:.0%}<extra></extra>",
    ))
    return _layout(fig, f"Piège MAE — segment « {segment} » (Zero en rouge : biais −100 %)",
                   "MAE (plus bas = mieux)", "Modèle")


def fig_rule_frequency(diag: pd.DataFrame) -> go.Figure:
    prim = diag[diag["is_primary"]]
    g = prim["rule_id"].value_counts().reindex(["R1", "R2", "R3"]).fillna(0)
    fig = go.Figure(go.Bar(
        x=[RULE_LABELS[r] for r in g.index], y=g.values,
        marker_color=[RULE_COLORS[r] for r in g.index],
        text=[int(v) for v in g.values], textposition="outside",
    ))
    return _layout(fig, "R2 (demande gonflée) est la cause primaire la plus fréquente",
                   "Règle (cause primaire)", "Nombre d'articles-modèles")


def fig_rule_segment_heatmap(diag: pd.DataFrame, segments: pd.DataFrame) -> go.Figure:
    prim = diag[diag["is_primary"]].merge(
        segments[["item_id", "segment"]], on="item_id", how="left")
    pivot = (prim.groupby(["rule_id", "segment"]).size()
             .unstack("segment").reindex(index=["R1", "R2", "R3"])
             .reindex(columns=[s for s in SEGMENT_ORDER if s in prim["segment"].unique()])
             .fillna(0))
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=list(pivot.columns), y=[RULE_LABELS[r] for r in pivot.index],
        colorscale="Blues", text=pivot.values.astype(int),
        texttemplate="%{text}", colorbar=dict(title="Articles"),
    ))
    return _layout(fig, "Quels segments concentrent chaque problème", "Segment", "Règle")


def fig_top_impact(diag: pd.DataFrame, n: int = 20) -> go.Figure:
    prim = diag[diag["is_primary"]].nlargest(n, "impact_units").iloc[::-1]
    label = prim["item_id"] + " · " + prim["model"]
    fig = go.Figure(go.Bar(
        x=prim["impact_units"], y=label, orientation="h",
        marker_color=[RULE_COLORS.get(r, "#666") for r in prim["rule_id"]],
        hovertemplate="%{y}<br>impact %{x:.0f} unités<extra></extra>",
    ))
    fig = _layout(fig, f"Top {n} des prévisions défaillantes par impact",
                  "Impact (Σ|prévision − réel| sur 28 j)", "")
    fig.update_layout(height=600)
    return fig


def fig_item_history(hist: pd.DataFrame, fc_item: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["d_num"], y=hist["sales"], mode="lines", name="ventes réelles",
        line=dict(color=INK2, width=1)))
    f = fc_item[fc_item["model"] == model]
    fig.add_trace(go.Scatter(
        x=f["d_num"], y=f["forecast"], mode="lines", name=f"prévision {model}",
        line=dict(color="#257de0", width=2)))
    return _layout(fig, f"Historique et prévision — {model}", "Jour (d_num)", "Ventes")
