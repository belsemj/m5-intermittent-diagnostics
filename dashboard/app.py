"""Tableau de bord M5 — prévision de demande intermittente & audit (cahier §8).

Lancement :  streamlit run dashboard/app.py
Lit les tables gold parquet locales (dossier data/).
"""
import streamlit as st
from _shared import (
    REFERENCE_MODEL,
    fig_rule_frequency,
    fig_segment_bars,
    load_diagnostics,
    load_metrics,
    load_segments,
)

st.set_page_config(page_title="M5 — Audit des prévisions", page_icon="📊", layout="wide")

st.title("Audit des prévisions de demande intermittente — M5 (CA_1)")
st.caption("Prévoir la demande intermittente, puis détecter automatiquement les "
           "prévisions défaillantes par un moteur de règles explicable.")

segments = load_segments()
metrics = load_metrics()
diag = load_diagnostics()

# --- KPIs ---
n_items = int(segments["item_id"].nunique())
pct_interm = segments["segment"].isin(["intermittent", "lumpy"]).mean() * 100
n_flagged = int(diag["item_id"].nunique())
m_ref = metrics[metrics["model"] == REFERENCE_MODEL].dropna(subset=["mase"])
mase_ref = (m_ref["mase"] * m_ref["n_items"]).sum() / m_ref["n_items"].sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Articles", f"{n_items:,}".replace(",", " "))
c2.metric("Intermittents + lumpy", f"{pct_interm:.0f} %")
c3.metric("Articles signalés", f"{n_flagged:,}".replace(",", " "),
          f"{n_flagged / n_items * 100:.0f} % du magasin")
c4.metric("Diagnostics", f"{len(diag):,}".replace(",", " "))
c5.metric(f"MASE médiane ({REFERENCE_MODEL})", f"{mase_ref:.2f}",
          help="Moyenne pondérée par segment ; MASE < 1 = mieux que le naïf")

st.divider()

col_left, col_right = st.columns(2)
with col_left:
    st.plotly_chart(fig_segment_bars(segments), width='stretch')
with col_right:
    st.plotly_chart(fig_rule_frequency(diag), width='stretch')

st.info("Navigation dans la barre latérale : Segmentation · Précision des modèles · "
        "Diagnostics · Fiche article.")
