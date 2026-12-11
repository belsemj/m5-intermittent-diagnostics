"""Page Segmentation : nuage ADI/CV², intermittence par catégorie et département."""
import streamlit as st
from _shared import SEGMENT_ORDER, fig_adi_cv2, fig_intermittency_by_cat, load_segments

st.set_page_config(page_title="Segmentation", page_icon="📊", layout="wide")
st.title("Segmentation Syntetos-Boylan")

segments = load_segments()

st.plotly_chart(fig_adi_cv2(segments), width='stretch')

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(fig_intermittency_by_cat(segments), width='stretch')
with col2:
    st.subheader("Répartition par département")
    pivot = (
        segments.assign(seg=segments["segment"])
        .pivot_table(index="dept_id", columns="seg", values="item_id",
                     aggfunc="count", fill_value=0)
        .reindex(columns=[s for s in SEGMENT_ORDER if s in segments["segment"].unique()],
                 fill_value=0)
    )
    st.dataframe(pivot, width='stretch')
