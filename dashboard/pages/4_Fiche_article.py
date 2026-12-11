"""Page Fiche article : historique, prévisions et règles déclenchées pour un article."""
import streamlit as st
from _shared import (
    MODEL_ORDER,
    fig_item_history,
    load_diagnostics,
    load_forecasts,
    load_segments,
    load_silver,
)

st.set_page_config(page_title="Fiche article", page_icon="📊", layout="wide")
st.title("Fiche article")

segments = load_segments()
forecasts = load_forecasts()
diag = load_diagnostics()

items = sorted(segments["item_id"].unique())
# Par défaut : l'article au plus fort impact (le plus intéressant à inspecter)
default_item = diag.nlargest(1, "impact_units")["item_id"].iloc[0] if not diag.empty else items[0]
item = st.selectbox("Article", items, index=items.index(default_item))

seg_row = segments[segments["item_id"] == item].iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Segment", seg_row["segment"])
c2.metric("ADI", f"{seg_row['adi']:.2f}" if seg_row["adi"] == seg_row["adi"] else "—")
c3.metric("CV²", f"{seg_row['cv2']:.2f}" if seg_row["cv2"] == seg_row["cv2"] else "—")

silver = load_silver(columns=["item_id", "d_num", "sales", "split"])
hist = silver[silver["item_id"] == item].sort_values("d_num")
fc_item = forecasts[forecasts["item_id"] == item]

model = st.selectbox("Modèle de prévision", MODEL_ORDER,
                     index=MODEL_ORDER.index("CrostonSBA"))
st.plotly_chart(fig_item_history(hist, fc_item, model), width='stretch')

st.subheader("Règles déclenchées (preuves)")
d_item = diag[diag["item_id"] == item]
if d_item.empty:
    st.success("Aucune prévision défaillante détectée pour cet article.")
else:
    st.dataframe(
        d_item[["model", "rule_id", "is_primary", "impact_units", "severity", "evidence"]]
        .sort_values(["model", "rule_id"]),
        width='stretch', hide_index=True,
    )
