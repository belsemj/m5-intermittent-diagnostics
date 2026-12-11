"""Page Diagnostics : fréquence des règles, segments touchés, top 20 par impact."""
import streamlit as st
from _shared import (
    fig_rule_frequency,
    fig_rule_segment_heatmap,
    fig_top_impact,
    load_diagnostics,
    load_segments,
)

st.set_page_config(page_title="Diagnostics", page_icon="📊", layout="wide")
st.title("Diagnostics des prévisions défaillantes")

diag = load_diagnostics()
segments = load_segments()

c1, c2, c3 = st.columns(3)
c1.metric("Diagnostics", f"{len(diag):,}".replace(",", " "))
c2.metric("Articles concernés", f"{diag['item_id'].nunique():,}".replace(",", " "))
c3.metric("Causes primaires", f"{int(diag['is_primary'].sum()):,}".replace(",", " "))

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(fig_rule_frequency(diag), width='stretch')
with col2:
    st.plotly_chart(fig_rule_segment_heatmap(diag, segments), width='stretch')

st.plotly_chart(fig_top_impact(diag, n=20), width='stretch')

st.subheader("Sévérité (terciles d'impact)")
sev = diag["severity"].value_counts().reindex(["élevée", "moyenne", "faible"]).fillna(0)
s1, s2, s3 = st.columns(3)
s1.metric("Élevée", int(sev.get("élevée", 0)))
s2.metric("Moyenne", int(sev.get("moyenne", 0)))
s3.metric("Faible", int(sev.get("faible", 0)))
