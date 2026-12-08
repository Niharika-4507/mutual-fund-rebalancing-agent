"""Plotly visualization builders for portfolio overlap, exposure, and rebalancing.

All chart rendering functions are isolated here so visualization styling,
responsive sizing, and data-mapping logic remain separate from Streamlit page
wiring and backend calculations.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.exceptions import AnalysisError

NAVY_PRIMARY = "#0F2942"
BLUE_PRIMARY = "#1D4ED8"
BLUE_ACCENT = "#3B82F6"
SLATE_MUTED = "#64748B"
SLATE_GRID = "#E2E8F0"
TEAL_TARGET = "#0F766E"
SURFACE_WHITE = "#FFFFFF"

FINT_DISCRETE_PALETTE = [
    "#0F2942",
    "#1D4ED8",
    "#0284C7",
    "#0F766E",
    "#475569",
    "#6366F1",
    "#0369A1",
    "#334155",
]

PLOTLY_CHART_CONFIG: dict[str, object] = {
    "responsive": True,
    "displayModeBar": False,
}


def _apply_fintech_layout(
    fig: go.Figure,
    title: str,
    height: int | None = None,
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent, responsive light-mode fintech typography and spacing."""
    layout_kwargs: dict[str, object] = {
        "title": {
            "text": title,
            "font": {"size": 15, "color": NAVY_PRIMARY, "family": "Inter, Segoe UI, sans-serif"},
            "x": 0.0,
            "xanchor": "left",
        },
        "font": {"size": 12, "color": "#334155", "family": "Inter, Segoe UI, sans-serif"},
        "paper_bgcolor": SURFACE_WHITE,
        "plot_bgcolor": SURFACE_WHITE,
        "autosize": True,
        "margin": {"l": 12, "r": 24, "t": 48, "b": 28},
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 11, "color": "#475569"},
            "title": {"text": ""},
        },
        "hoverlabel": {
            "bgcolor": NAVY_PRIMARY,
            "font": {"color": SURFACE_WHITE, "size": 12},
            "bordercolor": NAVY_PRIMARY,
        },
    }
    if height is not None:
        layout_kwargs["height"] = height

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        automargin=True,
        showgrid=True,
        gridcolor=SLATE_GRID,
        zeroline=False,
        linecolor=SLATE_GRID,
        tickfont={"size": 11, "color": "#475569"},
    )
    fig.update_yaxes(
        automargin=True,
        showgrid=False,
        zeroline=False,
        linecolor=SLATE_GRID,
        tickfont={"size": 11, "color": "#334155"},
    )
    return fig


def create_placeholder_figure(message: str) -> go.Figure:
    """Create a clean, responsive placeholder figure displaying a message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": SLATE_MUTED},
    )
    fig.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        paper_bgcolor=SURFACE_WHITE,
        plot_bgcolor=SURFACE_WHITE,
        autosize=True,
        height=260,
        margin={"l": 16, "r": 16, "t": 24, "b": 16},
    )
    return fig


def build_fund_top_holdings_chart(
    holdings_df: pd.DataFrame, fund_id: str
) -> go.Figure:
    """Build a horizontal bar chart of simulated holdings for a single fund."""
    fund_df = holdings_df[holdings_df["fund_id"] == fund_id].copy()
    if fund_df.empty:
        raise AnalysisError(f"No holdings found for fund_id '{fund_id}'.")

    fund_df = fund_df.sort_values("weight_pct", ascending=True)
    fund_name = fund_df["fund_name"].iloc[0]

    fig = px.bar(
        fund_df,
        x="weight_pct",
        y="company_name",
        color="sector",
        orientation="h",
        color_discrete_sequence=FINT_DISCRETE_PALETTE,
        labels={
            "weight_pct": "Fund-Level Weight (%)",
            "company_name": "",
            "sector": "Sector",
        },
        text=fund_df["weight_pct"].map(lambda v: f"{v:.2f}%"),
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Fund Weight: %{x:.2f}%<extra></extra>",
    )
    dynamic_height = max(280, min(420, 120 + 38 * len(fund_df)))
    _apply_fintech_layout(
        fig,
        title=f"Disclosed Fund-Level Holdings: {fund_name} (Simulated)",
        height=dynamic_height,
        show_legend=True,
    )
    max_x = float(fund_df["weight_pct"].max())
    fig.update_xaxes(range=[0, max_x * 1.22])
    return fig


def build_overlap_heatmap(overlap_matrix: pd.DataFrame) -> go.Figure:
    """Build a responsive Plotly heatmap for the pairwise fund overlap matrix."""
    if overlap_matrix.empty:
        raise AnalysisError("Overlap matrix is empty and cannot be plotted.")

    z_values = overlap_matrix.values
    text_labels = [[f"{val:.1f}%" for val in row] for row in z_values]
    max_val = max(40.0, float(overlap_matrix.to_numpy().max()))

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=overlap_matrix.columns.tolist(),
            y=overlap_matrix.index.tolist(),
            colorscale=[
                [0.0, "#F1F5F9"],
                [0.35, "#BFDBFE"],
                [0.7, "#3B82F6"],
                [1.0, "#0F2942"],
            ],
            zmin=0,
            zmax=max_val,
            xgap=2,
            ygap=2,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 12},
            hovertemplate=(
                "<b>%{y}</b> vs <b>%{x}</b><br>"
                "Overlap: %{z:.2f}%<extra></extra>"
            ),
            colorbar={
                "title": {"text": "%", "font": {"size": 11}},
                "thickness": 12,
                "len": 0.85,
            },
        )
    )
    dynamic_height = max(290, min(420, 140 + 48 * len(overlap_matrix)))
    _apply_fintech_layout(
        fig,
        title="Pairwise Holdings Overlap Matrix (%)",
        height=dynamic_height,
        show_legend=False,
    )
    fig.update_xaxes(showgrid=False, side="bottom")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def build_stock_exposure_chart(
    stock_exposure_df: pd.DataFrame, top_n: int = 10
) -> go.Figure:
    """Build a horizontal bar chart for top weighted portfolio stock exposures."""
    if stock_exposure_df.empty:
        return create_placeholder_figure("No stock exposure data available.")

    plot_df = (
        stock_exposure_df.head(top_n)
        .sort_values("portfolio_exposure_pct", ascending=True)
        .copy()
    )
    fig = px.bar(
        plot_df,
        x="portfolio_exposure_pct",
        y="stock_symbol",
        color="sector",
        orientation="h",
        color_discrete_sequence=FINT_DISCRETE_PALETTE,
        labels={
            "portfolio_exposure_pct": "Portfolio Exposure (%)",
            "stock_symbol": "",
            "sector": "Sector",
        },
        custom_data=["company_name", "fund_count"],
        text=plot_df["portfolio_exposure_pct"].map(lambda v: f"{v:.2f}%"),
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b> (%{customdata[0]})<br>"
            "Portfolio Exposure: %{x:.2f}%<br>"
            "Held by %{customdata[1]} fund(s)<extra></extra>"
        ),
    )
    dynamic_height = max(290, min(440, 110 + 34 * len(plot_df)))
    _apply_fintech_layout(
        fig,
        title=f"Top {len(plot_df)} Portfolio Stock Exposures (Tracked Holdings)",
        height=dynamic_height,
        show_legend=True,
    )
    max_x = float(plot_df["portfolio_exposure_pct"].max())
    fig.update_xaxes(range=[0, max_x * 1.22])
    return fig


def build_sector_exposure_chart(sector_exposure_df: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart summarizing sector-level portfolio exposure."""
    if sector_exposure_df.empty:
        return create_placeholder_figure("No sector exposure data available.")

    plot_df = sector_exposure_df.sort_values(
        "portfolio_exposure_pct", ascending=True
    ).copy()
    fig = px.bar(
        plot_df,
        x="portfolio_exposure_pct",
        y="sector",
        orientation="h",
        labels={
            "portfolio_exposure_pct": "Portfolio Exposure (%)",
            "sector": "",
        },
        custom_data=["stock_count"],
        text=plot_df["portfolio_exposure_pct"].map(lambda v: f"{v:.2f}%"),
    )
    fig.update_traces(
        marker_color=BLUE_PRIMARY,
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Portfolio Exposure: %{x:.2f}%<br>"
            "Unique Stocks: %{customdata[0]}<extra></extra>"
        ),
    )
    dynamic_height = max(290, min(420, 110 + 34 * len(plot_df)))
    _apply_fintech_layout(
        fig,
        title="Sector-Level Portfolio Exposure (Tracked Holdings)",
        height=dynamic_height,
        show_legend=False,
    )
    max_x = float(plot_df["portfolio_exposure_pct"].max())
    fig.update_xaxes(range=[0, max_x * 1.22])
    return fig


def build_before_after_allocation_chart(
    comparison_df: pd.DataFrame,
) -> go.Figure:
    """Build a grouped bar chart comparing current vs. target fund allocations (%)."""
    if comparison_df.empty:
        return create_placeholder_figure("No allocation comparison available.")

    melted = comparison_df.melt(
        id_vars=["fund_id"],
        value_vars=["current_pct", "target_pct"],
        var_name="Stage",
        value_name="Allocation (%)",
    )
    melted["Stage"] = melted["Stage"].map(
        {"current_pct": "Current (%)", "target_pct": "Target (%)"}
    )

    fig = px.bar(
        melted,
        x="fund_id",
        y="Allocation (%)",
        color="Stage",
        barmode="group",
        labels={"fund_id": ""},
        color_discrete_map={
            "Current (%)": "#94A3B8",
            "Target (%)": BLUE_PRIMARY,
        },
        text=melted["Allocation (%)"].map(lambda v: f"{v:.1f}%"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    _apply_fintech_layout(
        fig,
        title="Before vs. After Fund Allocation (%)",
        height=340,
        show_legend=True,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(
        showgrid=True,
        gridcolor=SLATE_GRID,
        range=[0, max(65.0, float(melted["Allocation (%)"].max()) * 1.22)],
    )
    return fig


def build_before_after_sector_chart(
    before_sector_df: pd.DataFrame,
    after_sector_df: pd.DataFrame,
) -> go.Figure:
    """Build a grouped bar chart comparing current vs. post-rebalancing sector exposure."""
    if before_sector_df.empty or after_sector_df.empty:
        return create_placeholder_figure("Sector comparison data unavailable.")

    before_clean = before_sector_df[["sector", "portfolio_exposure_pct"]].rename(
        columns={"portfolio_exposure_pct": "Current (%)"}
    )
    after_clean = after_sector_df[["sector", "portfolio_exposure_pct"]].rename(
        columns={"portfolio_exposure_pct": "Target (%)"}
    )
    merged = before_clean.merge(after_clean, on="sector", how="outer").fillna(0.0)
    merged = merged.sort_values("Current (%)", ascending=False)

    melted = merged.melt(
        id_vars=["sector"],
        value_vars=["Current (%)", "Target (%)"],
        var_name="Stage",
        value_name="Portfolio Exposure (%)",
    )

    fig = px.bar(
        melted,
        x="sector",
        y="Portfolio Exposure (%)",
        color="Stage",
        barmode="group",
        labels={"sector": ""},
        color_discrete_map={
            "Current (%)": "#94A3B8",
            "Target (%)": TEAL_TARGET,
        },
        text=melted["Portfolio Exposure (%)"].map(lambda v: f"{v:.1f}%"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    _apply_fintech_layout(
        fig,
        title="Before vs. After Sector Exposure (Tracked Holdings)",
        height=340,
        show_legend=True,
    )
    fig.update_xaxes(showgrid=False, tickangle=-20)
    fig.update_yaxes(
        showgrid=True,
        gridcolor=SLATE_GRID,
        range=[0, max(20.0, float(melted["Portfolio Exposure (%)"].max()) * 1.25)],
    )
    return fig
