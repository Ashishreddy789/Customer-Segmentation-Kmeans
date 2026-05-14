"""
Module 3: Visualization
- Elbow curve chart
- 2-D cluster scatter plot (Income vs Spending)
- Age distribution per cluster
- Cluster profile bar charts
All return Plotly figures so Streamlit can render them interactively.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


PALETTE = px.colors.qualitative.Bold


def plot_elbow(wcss: dict, optimal_k: int = None):
    """Elbow curve: WCSS vs number of clusters."""
    ks = list(wcss.keys())
    values = list(wcss.values())

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ks, y=values,
        mode="lines+markers",
        line=dict(color="#4F8EF7", width=3),
        marker=dict(size=8, color="#4F8EF7"),
        name="WCSS"
    ))

    if optimal_k:
        fig.add_vline(
            x=optimal_k, line_dash="dash", line_color="#FF6361",
            annotation_text=f"Optimal K = {optimal_k}",
            annotation_position="top right"
        )

    fig.update_layout(
        title="📉 Elbow Method – Optimal Number of Clusters",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="WCSS (Inertia)",
        template="plotly_white",
        height=420,
    )
    return fig


def plot_clusters_2d(df: pd.DataFrame, x_col: str, y_col: str, k: int):
    """Scatter plot coloured by cluster, with centroids."""
    df = df.copy()
    df["Cluster"] = df["Cluster"].astype(str)

    fig = px.scatter(
        df, x=x_col, y=y_col,
        color="Cluster",
        color_discrete_sequence=PALETTE,
        title=f"🎯 Customer Clusters – {x_col} vs {y_col}",
        labels={"Cluster": "Cluster"},
        hover_data=df.columns.tolist(),
        template="plotly_white",
        height=500,
    )
    fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(width=0.5, color="white")))
    return fig


def plot_age_distribution(df: pd.DataFrame):
    """Box plot of Age per cluster."""
    df = df.copy()
    df["Cluster"] = df["Cluster"].astype(str)
    fig = px.box(
        df, x="Cluster", y="Age",
        color="Cluster",
        color_discrete_sequence=PALETTE,
        title="📊 Age Distribution per Cluster",
        template="plotly_white",
        height=420,
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_income_spending(df: pd.DataFrame):
    """Violin plot of income and spending side by side per cluster."""
    df = df.copy()
    df["Cluster"] = df["Cluster"].astype(str)

    fig = go.Figure()
    clusters = sorted(df["Cluster"].unique())
    for i, c in enumerate(clusters):
        sub = df[df["Cluster"] == c]
        color = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Violin(
            x=sub["Cluster"],
            y=sub["Annual Income (k$)"],
            name=f"C{c} Income",
            side="negative",
            line_color=color,
            fillcolor=color,
            opacity=0.6,
            legendgroup=c,
        ))
        fig.add_trace(go.Violin(
            x=sub["Cluster"],
            y=sub["Spending Score (1-100)"],
            name=f"C{c} Spending",
            side="positive",
            line_color=color,
            fillcolor=color,
            opacity=0.3,
            legendgroup=c,
            showlegend=False,
        ))

    fig.update_layout(
        violingap=0, violinmode="overlay",
        title="🎻 Income (left) vs Spending Score (right) per Cluster",
        yaxis_title="Value",
        template="plotly_white",
        height=450,
    )
    return fig


def plot_gender_pie(df: pd.DataFrame, cluster_id: int):
    """Pie chart of gender breakdown for a specific cluster."""
    sub = df[df["Cluster"] == cluster_id]
    counts = sub["Gender"].value_counts().reset_index()
    counts.columns = ["Gender", "Count"]
    fig = px.pie(
        counts, names="Gender", values="Count",
        title=f"Gender Distribution – Cluster {cluster_id}",
        color_discrete_sequence=PALETTE,
        template="plotly_white",
        height=380,
    )
    return fig


def plot_profile_radar(profile_df: pd.DataFrame):
    """Radar chart comparing clusters across avg Age, Income, Spending."""
    categories = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    fig = go.Figure()
    for _, row in profile_df.iterrows():
        values = [row[c] for c in categories]
        values += [values[0]]  # close the loop
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill="toself",
            name=f"Cluster {int(row['Cluster'])}",
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        title="🕸️ Cluster Profile Radar Chart",
        template="plotly_white",
        height=480,
    )
    return fig


def plot_cluster_size(profile_df: pd.DataFrame):
    """Bar chart of customer count per cluster."""
    fig = px.bar(
        profile_df,
        x="Cluster", y="Customer Count",
        color="Cluster",
        color_discrete_sequence=PALETTE,
        text="Customer Count",
        title="👥 Customer Count per Cluster",
        template="plotly_white",
        height=380,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return fig
