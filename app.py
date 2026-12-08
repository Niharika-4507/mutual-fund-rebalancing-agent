"""Streamlit application entrypoint for the Mutual Fund Overlap & Rebalancing Agent.

Coordinates responsive UI presentation and delegates all financial calculations,
portfolio overlap diagnostics, and rebalancing recommendations to backend modules.
"""

from __future__ import annotations

import streamlit as st

from data.holdings_loader import list_available_funds, load_holdings_data
from src.agent.rebalancing_agent import RebalancingAgent, RebalancingRequest
from src.exceptions import MutualFundAgentError
from src.portfolio_analyzer import PortfolioAnalyzer, PortfolioOverlapReport
from src.ui.charts import (
    PLOTLY_CHART_CONFIG,
    build_before_after_allocation_chart,
    build_before_after_sector_chart,
    build_fund_top_holdings_chart,
    build_overlap_heatmap,
    build_sector_exposure_chart,
    build_stock_exposure_chart,
)
from src.ui.components import (
    build_allocation_comparison_df,
    format_stock_exposure_for_display,
    render_active_context_bar,
    render_agent_warnings,
    render_app_header,
    render_diagnostic_notes,
    render_portfolio_kpis,
    render_rebalancing_summary_and_actions,
    render_section_header,
    render_sidebar_controls,
)


def _render_overlap_tab(report: PortfolioOverlapReport) -> None:
    """Render KPIs, pairwise overlap, common holdings, stock, and sector exposure."""
    render_portfolio_kpis(report)
    render_diagnostic_notes(report.notes)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        render_section_header(
            "Pairwise Fund Overlap Matrix",
            "Sum of minimum fund-level holding weights across shared stocks.",
        )
        st.plotly_chart(
            build_overlap_heatmap(report.overlap_matrix),
            width="stretch",
            config=PLOTLY_CHART_CONFIG,
        )
        st.dataframe(
            report.overlap_matrix.style.format("{:.2f}%"),
            width="stretch",
        )

    with col_right:
        render_section_header(
            "Sector-Level Portfolio Exposure",
            "Capital-weighted sector share across disclosed fund holdings.",
        )
        st.plotly_chart(
            build_sector_exposure_chart(report.sector_exposure),
            width="stretch",
            config=PLOTLY_CHART_CONFIG,
        )
        sector_display = report.sector_exposure.rename(
            columns={
                "sector": "Sector",
                "portfolio_exposure_pct": "Portfolio Exposure (%)",
                "stock_count": "Unique Stocks",
            }
        )
        st.dataframe(
            sector_display,
            width="stretch",
            hide_index=True,
            column_config={
                "Portfolio Exposure (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    render_section_header(
        "Common Stock Holdings Across Selected Funds",
        "Fund-level weights show each stock inside an individual scheme; Portfolio Exposure (%) reflects your capital-weighted exposure.",
    )
    if report.common_holdings.empty:
        st.info(
            "No common stock holdings were found among the selected funds within "
            "the disclosed holdings dataset."
        )
    else:
        st.dataframe(
            format_stock_exposure_for_display(report.common_holdings),
            width="stretch",
            hide_index=True,
            column_config={
                "Portfolio Exposure (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    render_section_header(
        "Weighted Stock Exposure (All Tracked Holdings)",
        "Look-through portfolio weight across every disclosed stock in the selected funds.",
    )
    st.plotly_chart(
        build_stock_exposure_chart(report.stock_exposure, top_n=10),
        width="stretch",
        config=PLOTLY_CHART_CONFIG,
    )
    st.dataframe(
        format_stock_exposure_for_display(report.stock_exposure),
        width="stretch",
        hide_index=True,
        column_config={
            "Portfolio Exposure (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )


def _render_rebalancing_tab(
    analyzer: PortfolioAnalyzer,
    agent: RebalancingAgent,
    report: PortfolioOverlapReport,
    invested_amounts: dict[str, float],
    risk_profile: str,
    max_overlap_pct: float,
) -> None:
    """Execute RebalancingAgent and display targets, actions, and comparisons."""
    try:
        request = RebalancingRequest(
            current_allocations=invested_amounts,
            overlap_report=report,
            risk_profile=risk_profile,
            max_overlap_threshold_pct=max_overlap_pct,
        )
        recommendation = agent.generate_recommendations(request)
    except MutualFundAgentError as exc:
        st.error(f"Could not generate rebalancing recommendations: {exc}")
        return

    render_rebalancing_summary_and_actions(recommendation, risk_profile)

    comparison_df = build_allocation_comparison_df(report, recommendation)
    if not comparison_df.empty:
        render_section_header(
            "Current vs. Target Portfolio Allocation",
            "Target weights sum to 100.00% while preserving total invested capital.",
        )
        display_comp = comparison_df.rename(
            columns={
                "fund_id": "Fund ID",
                "fund_name": "Fund Name",
                "current_pct": "Current (%)",
                "target_pct": "Target (%)",
                "delta_pct": "Change (%)",
                "current_amount": "Current Amount (INR)",
                "target_amount": "Target Amount (INR)",
                "delta_amount": "Amount Change (INR)",
            }
        )
        st.dataframe(
            display_comp,
            width="stretch",
            hide_index=True,
            column_config={
                "Current (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Target (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Current Amount (INR)": st.column_config.NumberColumn(format="INR %,.2f"),
                "Target Amount (INR)": st.column_config.NumberColumn(format="INR %,.2f"),
                "Amount Change (INR)": st.column_config.NumberColumn(format="INR %+,.2f"),
            },
        )

        # Compute post-rebalancing sector exposure strictly via backend analyzer
        after_report: PortfolioOverlapReport | None = None
        if recommendation.target_amounts and all(
            amt > 0 for amt in recommendation.target_amounts.values()
        ):
            try:
                after_report = analyzer.analyze_portfolio(
                    fund_ids=report.selected_fund_ids,
                    invested_amounts=recommendation.target_amounts,
                )
            except MutualFundAgentError:
                after_report = None

        render_section_header(
            "Before & After Portfolio Comparison",
            "Visual comparison of fund allocations and resulting tracked sector exposures.",
        )
        chart_col1, chart_col2 = st.columns(2, gap="medium")
        with chart_col1:
            st.plotly_chart(
                build_before_after_allocation_chart(comparison_df),
                width="stretch",
                config=PLOTLY_CHART_CONFIG,
            )
        with chart_col2:
            if after_report is not None and not after_report.sector_exposure.empty:
                st.plotly_chart(
                    build_before_after_sector_chart(
                        report.sector_exposure, after_report.sector_exposure
                    ),
                    width="stretch",
                    config=PLOTLY_CHART_CONFIG,
                )
            else:
                st.plotly_chart(
                    build_sector_exposure_chart(report.sector_exposure),
                    width="stretch",
                    config=PLOTLY_CHART_CONFIG,
                )

    render_agent_warnings(recommendation.warnings)


def main() -> None:
    """Initialize backend services and render the Streamlit advisory application."""
    st.set_page_config(
        page_title="MF Overlap & Rebalancing Agent",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    render_app_header()

    try:
        holdings_df = load_holdings_data()
        funds_df = list_available_funds(holdings_df)
        analyzer = PortfolioAnalyzer(holdings_df)
        agent = RebalancingAgent()
    except MutualFundAgentError as exc:
        st.error(f"Application initialization error: {exc}")
        st.stop()
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        st.error(f"Unexpected error while starting the application: {exc}")
        st.stop()

    selected_fund_ids, invested_amounts, risk_profile, max_overlap_pct = (
        render_sidebar_controls(funds_df, agent)
    )
    render_active_context_bar(
        selected_fund_ids=selected_fund_ids,
        invested_amounts=invested_amounts,
        risk_profile=risk_profile,
        max_overlap_pct=max_overlap_pct,
    )

    tab_overlap, tab_agent, tab_funds = st.tabs(
        [
            "Portfolio Overlap & Exposure",
            "AI Rebalancing Plan",
            "Available Simulated Funds",
        ]
    )

    with tab_funds:
        render_section_header(
            "Available Simulated Indian Mutual Funds",
            "Synthetic scheme directory used for portfolio overlap and rebalancing analysis.",
        )
        st.dataframe(
            funds_df.rename(
                columns={
                    "fund_id": "Fund ID",
                    "fund_name": "Fund Name",
                    "category": "Category",
                    "amc": "AMC",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        preview_options = (
            selected_fund_ids if selected_fund_ids else funds_df["fund_id"].tolist()
        )
        if preview_options:
            preview_fund = st.selectbox(
                "Preview Disclosed Holdings by Fund",
                options=preview_options,
                format_func=lambda fid: (
                    f"{funds_df.loc[funds_df['fund_id'] == fid, 'fund_name'].iloc[0]} ({fid})"
                ),
            )
            try:
                st.plotly_chart(
                    build_fund_top_holdings_chart(holdings_df, preview_fund),
                    width="stretch",
                    config=PLOTLY_CHART_CONFIG,
                )
            except MutualFundAgentError as exc:
                st.warning(str(exc))

    # Validate user selections before running portfolio analysis & rebalancing
    if len(selected_fund_ids) < 2:
        message = (
            "Select at least **two mutual funds** in the sidebar to compute "
            "portfolio overlap and rebalancing recommendations."
        )
        with tab_overlap:
            st.warning(message)
        with tab_agent:
            st.warning(message)
        return

    invalid_funds = [fid for fid, amt in invested_amounts.items() if amt <= 0]
    if invalid_funds:
        message = (
            "Enter a strictly **positive invested amount (> 0)** for every selected "
            f"fund: {', '.join(invalid_funds)}."
        )
        with tab_overlap:
            st.error(message)
        with tab_agent:
            st.error(message)
        return

    try:
        report = analyzer.analyze_portfolio(
            fund_ids=selected_fund_ids,
            invested_amounts=invested_amounts,
        )
    except MutualFundAgentError as exc:
        with tab_overlap:
            st.error(f"Portfolio analysis failed: {exc}")
        with tab_agent:
            st.error(f"Rebalancing unavailable because portfolio analysis failed: {exc}")
        return

    with tab_overlap:
        _render_overlap_tab(report)

    with tab_agent:
        _render_rebalancing_tab(
            analyzer=analyzer,
            agent=agent,
            report=report,
            invested_amounts=invested_amounts,
            risk_profile=risk_profile,
            max_overlap_pct=max_overlap_pct,
        )


if __name__ == "__main__":
    main()
