"""
Customer Segmentation using K-Means Clustering
Streamlit Frontend Application
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# ── path setup ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from preprocessing import load_data, preprocess_data, scale_features, get_feature_options
from clustering import (
    compute_elbow, find_optimal_k, train_kmeans,
    assign_clusters, compute_silhouette, get_cluster_profiles
)
from visualization import (
    plot_elbow, plot_clusters_2d, plot_age_distribution,
    plot_income_spending, plot_gender_pie, plot_profile_radar, plot_cluster_size
)

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4F8EF7, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6B7280;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F9FAFB;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        border-left: 4px solid #4F8EF7;
    }
    .segment-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        background: #EEF2FF;
        color: #4338CA;
        margin: 0.2rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.4rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🛍️ Customer Segmentation</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">K-Means Clustering · Identify & target customer groups</div>', unsafe_allow_html=True)
st.divider()

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/clustering.png", width=72)
    st.title("⚙️ Configuration")
    st.divider()

    # Dataset
    st.subheader("📂 Dataset")
    default_path = os.path.join(BASE_DIR, "data", "Mall_Customers.xlsx")
    uploaded = st.file_uploader("Upload your own dataset (.xlsx)", type=["xlsx"])
    if uploaded:
        filepath = uploaded
    elif os.path.exists(default_path):
        filepath = default_path
        st.success("Using bundled Mall Customers dataset ✅")
    else:
        st.error("No dataset found. Please upload an Excel file.")
        st.stop()

    st.divider()

    # Features
    st.subheader("🔢 Features for Clustering")
    feature_options = get_feature_options()
    selected_features = st.multiselect(
        "Select features",
        options=feature_options,
        default=["Annual Income (k$)", "Spending Score (1-100)"],
        help="Choose 2 or 3 features for best results."
    )
    if len(selected_features) < 2:
        st.warning("Please select at least 2 features.")
        st.stop()

    st.divider()

    # K selection
    st.subheader("🎯 Number of Clusters (K)")
    auto_k = st.toggle("Auto-detect optimal K", value=True)
    if not auto_k:
        manual_k = st.slider("Choose K", min_value=2, max_value=10, value=5)

    max_k_elbow = st.slider("Max K for Elbow plot", 3, 12, 10)
    st.divider()
    run_btn = st.button("▶ Run Segmentation", use_container_width=True, type="primary")

# ── main logic ────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

if run_btn:
    with st.spinner("Loading and preprocessing data..."):
        raw_df = load_data(filepath) if isinstance(filepath, str) else load_data(filepath)
        if isinstance(filepath, str):
            raw_df = load_data(filepath)
        else:
            raw_df = pd.read_excel(filepath)
            raw_df.columns = raw_df.columns.str.strip()

        processed_df, label_encoders = preprocess_data(raw_df)
        scaled_data, scaler = scale_features(processed_df, selected_features)

    with st.spinner("Computing Elbow curve..."):
        wcss = compute_elbow(scaled_data, max_k=max_k_elbow)
        optimal_k = find_optimal_k(wcss)

    k = optimal_k if auto_k else manual_k

    with st.spinner(f"Training K-Means with K = {k}..."):
        model = train_kmeans(scaled_data, k)
        clustered_df = assign_clusters(processed_df, model, scaled_data)
        sil_score = compute_silhouette(scaled_data, model.labels_)

    with st.spinner("Building cluster profiles..."):
        profile_df = get_cluster_profiles(clustered_df, raw_df, k)

    # Attach cluster to raw df for display
    raw_df_with_clusters = raw_df.copy()
    raw_df_with_clusters.columns = raw_df_with_clusters.columns.str.strip()
    raw_df_with_clusters["Cluster"] = model.labels_

    st.session_state.results = {
        "raw_df": raw_df_with_clusters,
        "clustered_df": clustered_df,
        "wcss": wcss,
        "optimal_k": optimal_k,
        "k": k,
        "sil_score": sil_score,
        "profile_df": profile_df,
        "selected_features": selected_features,
        "model": model,
    }
    st.success(f"✅ Segmentation complete! Found {k} clusters.")

# ── display results ────────────────────────────────────────────────────────────
if st.session_state.results:
    r = st.session_state.results
    raw_df        = r["raw_df"]
    clustered_df  = r["clustered_df"]
    wcss          = r["wcss"]
    optimal_k     = r["optimal_k"]
    k             = r["k"]
    sil_score     = r["sil_score"]
    profile_df    = r["profile_df"]
    sel_feats     = r["selected_features"]

    # ── KPIs ──────────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👥 Total Customers", len(raw_df))
    col2.metric("🎯 Clusters (K)", k)
    col3.metric("📐 Silhouette Score", f"{sil_score:.3f}", help="Ranges −1 to +1. Higher = better defined clusters.")
    col4.metric("🔍 Auto-detected K", optimal_k)

    st.divider()

    # ── tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📉 Elbow Method",
        "🎯 Cluster Plots",
        "📊 Distribution Analysis",
        "🧩 Cluster Profiles",
        "📋 Data Table",
        "💡 Business Insights",
    ])

    # ── Tab 1: Elbow ──────────────────────────────────────────────────────────
    with tabs[0]:
        st.subheader("Elbow Method – Finding Optimal K")
        st.markdown(
            "The **Elbow Method** plots WCSS (Within-Cluster Sum of Squares) for different values of K. "
            "The 'elbow' point indicates the best K — beyond which adding more clusters gives diminishing returns."
        )
        st.plotly_chart(plot_elbow(wcss, optimal_k), use_container_width=True)
        st.info(f"🔵 Auto-detected optimal K = **{optimal_k}** | Running with K = **{k}**")

    # ── Tab 2: Cluster Scatter ────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("Customer Cluster Visualisation")
        col_a, col_b = st.columns(2)
        with col_a:
            x_axis = st.selectbox("X-axis", sel_feats, index=0)
        with col_b:
            remaining = [f for f in sel_feats if f != x_axis]
            y_axis = st.selectbox("Y-axis", remaining if remaining else sel_feats, index=0)

        if x_axis != y_axis:
            fig_scatter = plot_clusters_2d(raw_df, x_axis, y_axis, k)
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.warning("Please select different features for X and Y axes.")

        # Full 3-feature scatter if 3 features selected
        if len(sel_feats) == 3:
            st.markdown("---")
            st.subheader("All 3 Features")
            import plotly.express as px
            fig3 = px.scatter_3d(
                raw_df,
                x=sel_feats[0], y=sel_feats[1], z=sel_feats[2],
                color=raw_df["Cluster"].astype(str),
                title="3D Cluster View",
                template="plotly_white",
                height=550,
            )
            st.plotly_chart(fig3, use_container_width=True)

    # ── Tab 3: Distribution ───────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("Distribution Analysis")
        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(plot_age_distribution(raw_df), use_container_width=True)
        with col_d:
            st.plotly_chart(plot_cluster_size(profile_df), use_container_width=True)

        st.plotly_chart(plot_income_spending(raw_df), use_container_width=True)

        # Gender per cluster
        st.subheader("Gender Breakdown per Cluster")
        gender_cols = st.columns(min(k, 5))
        for i in range(k):
            with gender_cols[i % len(gender_cols)]:
                if "Gender" in raw_df.columns:
                    st.plotly_chart(plot_gender_pie(raw_df, i), use_container_width=True)

    # ── Tab 4: Profiles ───────────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("Cluster Profiles Summary")
        st.plotly_chart(plot_profile_radar(profile_df), use_container_width=True)

        for _, row in profile_df.iterrows():
            cid = int(row["Cluster"])
            label = row.get("Segment Label", f"Cluster {cid}")
            with st.expander(f"Cluster {cid} — {label}", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Avg Age", f"{row['Age']:.1f} yrs")
                c2.metric("Avg Income", f"${row['Annual Income (k$)']:.1f}k")
                c3.metric("Avg Spend Score", f"{row['Spending Score (1-100)']:.1f}")
                c4.metric("Customers", int(row["Customer Count"]))

    # ── Tab 5: Data Table ─────────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("Customer Data with Cluster Labels")
        cluster_filter = st.multiselect(
            "Filter by Cluster", options=sorted(raw_df["Cluster"].unique()),
            default=sorted(raw_df["Cluster"].unique())
        )
        filtered = raw_df[raw_df["Cluster"].isin(cluster_filter)]
        st.dataframe(filtered, use_container_width=True, height=450)
        st.download_button(
            "⬇️ Download Segmented Data as CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="segmented_customers.csv",
            mime="text/csv",
        )

    # ── Tab 6: Business Insights ──────────────────────────────────────────────
    with tabs[5]:
        st.subheader("💡 Business Insights & Marketing Recommendations")

        for _, row in profile_df.iterrows():
            cid   = int(row["Cluster"])
            label = row.get("Segment Label", f"Cluster {cid}")
            income = row.get("Annual Income (k$)", 0)
            spend  = row.get("Spending Score (1-100)", 0)
            count  = int(row.get("Customer Count", 0))

            # Dynamic recommendation
            if "Premium" in label:
                rec = "Offer VIP loyalty programs, premium products, and exclusive early access."
            elif "High Income, Low Spend" in label:
                rec = "Target with high-quality, aspirational campaigns. Emphasise value & exclusivity."
            elif "Budget Enthusiast" in label:
                rec = "Offer discount coupons, flash sales, and buy-more-save-more deals."
            elif "Low Income, Low Spend" in label:
                rec = "Focus on budget bundles, instalment plans, and essential-category promotions."
            else:
                rec = "Engage with personalised recommendations and seasonal offers."

            st.markdown(f"""
<div style="border: 1px solid #E5E7EB; border-radius: 12px; padding: 1rem 1.5rem; margin-bottom: 1rem;">
  <h4 style="margin-bottom: 0.4rem;">Cluster {cid} &nbsp;·&nbsp; {label}</h4>
  <p style="color: #6B7280; margin: 0.2rem 0;">
    👥 {count} customers &nbsp;|&nbsp;
    💰 Avg Income: ${income:.1f}k &nbsp;|&nbsp;
    🛒 Avg Spend Score: {spend:.1f}
  </p>
  <hr style="margin: 0.6rem 0; border-color: #F3F4F6;">
  <p style="margin: 0;"><strong>📢 Recommendation:</strong> {rec}</p>
</div>
""", unsafe_allow_html=True)

else:
    # Landing state
    st.info("👈 Configure the settings in the sidebar and click **▶ Run Segmentation** to begin.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        ### 📂 Step 1
        Upload your own dataset or use the bundled Mall Customers dataset.
        """)
    with col2:
        st.markdown("""
        ### ⚙️ Step 2
        Select clustering features and K (or let the app auto-detect it).
        """)
    with col3:
        st.markdown("""
        ### 📊 Step 3
        Explore charts, cluster profiles, and marketing insights.
        """)
