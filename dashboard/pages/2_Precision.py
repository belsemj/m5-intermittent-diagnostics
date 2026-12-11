"""Page Précision : comparaison des modèles par segment, démonstration du piège MAE."""
import streamlit as st
from _shared import SEGMENT_ORDER, fig_mase_by_model, load_metrics

st.set_page_config(page_title="Précision", page_icon="📊", layout="wide")
st.title("Précision des modèles")

metrics = load_metrics()
present = [s for s in SEGMENT_ORDER if s in metrics["segment"].unique()]
default = present.index("intermittent") if "intermittent" in present else 0
segment = st.selectbox("Segment", present, index=default)

st.plotly_chart(fig_mase_by_model(metrics, segment), width='stretch')

st.caption("Le modèle **Zero** affiche une MAE compétitive mais un biais de **−100 %** "
           "(il ne commande jamais rien) : c'est le piège de la MAE sur l'intermittent. "
           "Les méthodes dédiées (TSB, SBA) dominent en MAE avec un biais quasi nul.")

st.subheader("Métriques détaillées (modèle × segment)")
show = metrics.copy()
for c in ["mae", "mase", "cum_error_abs_mean"]:
    show[c] = show[c].round(3)
show["bias"] = (show["bias"] * 100).round(1)
show = show.rename(columns={"bias": "bias_%"}).sort_values(["segment", "mae"])
st.dataframe(show, width='stretch', hide_index=True)
