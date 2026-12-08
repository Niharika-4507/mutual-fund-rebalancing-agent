"""Reusable Streamlit UI components, responsive styling, and formatters."""

from __future__ import annotations

import html
from typing import Mapping

import pandas as pd
import streamlit as st

from src.agent.rebalancing_agent import (
    RebalancingAgent,
    RebalancingRecommendation,
    RiskProfilePolicy,
)
from src.portfolio_analyzer import PortfolioOverlapReport

_FINTECH_CSS = """
<style>
  :root {
    --fint-bg: #F7F9FC;
    --fint-surface: #FFFFFF;
    --fint-border: #E2E8F0;
    --fint-navy: #0F2942;
    --fint-blue: #1D4ED8;
    --fint-blue-soft: #EFF6FF;
    --fint-slate: #475569;
    --fint-muted: #64748B;
    --fint-teal: #0F766E;
    --fint-teal-soft: #F0FDFA;
    --fint-amber-bg: #FFFBEB;
    --fint-amber-border: #D97706;
    --fint-amber-text: #78350F;
  }

  html, body, .stApp {
    background-color: var(--fint-bg);
    color: var(--fint-navy);
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    max-width: 100%;
    overflow-x: hidden;
  }

  [data-testid="stAppViewContainer"],
  [data-testid="stMain"] {
    max-width: 100%;
    overflow-x: hidden;
  }

  [data-testid="stMainBlockContainer"],
  .main .block-container {
    width: 100% !important;
    max-width: 1440px !important;
    padding: 1.5rem 2rem 2.75rem 2rem !important;
    box-sizing: border-box !important;
  }

  [data-testid="stSidebar"] {
    background-color: var(--fint-surface);
    border-right: 1px solid var(--fint-border);
  }

  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--fint-slate);
  }

  /* Header Card */
  .fint-header {
    background-color: var(--fint-surface);
    border: 1px solid var(--fint-border);
    border-top: 3px solid var(--fint-navy);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 2px rgba(15, 41, 66, 0.04);
  }

  .fint-header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.4rem;
  }

  .fint-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fint-blue);
  }

  .fint-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }

  .fint-badge {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--fint-border);
    background-color: #F8FAFC;
    color: var(--fint-slate);
  }

  .fint-badge-sim {
    border-color: #FDE68A;
    background-color: var(--fint-amber-bg);
    color: var(--fint-amber-text);
  }

  .fint-title {
    margin: 0.15rem 0 0.35rem 0;
    font-size: clamp(1.3rem, 2.1vw, 1.85rem);
    font-weight: 700;
    line-height: 1.2;
    color: var(--fint-navy);
  }

  .fint-subtitle {
    margin: 0;
    font-size: 0.92rem;
    line-height: 1.5;
    color: var(--fint-slate);
  }

  .fint-disclosure-bar {
    background-color: var(--fint-amber-bg);
    border: 1px solid #FDE68A;
    border-left: 4px solid var(--fint-amber-border);
    border-radius: 8px;
    padding: 0.7rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.84rem;
    line-height: 1.45;
    color: var(--fint-amber-text);
  }

  /* Active Context Strip */
  .fint-context-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem 1.25rem;
    background-color: var(--fint-surface);
    border: 1px solid var(--fint-border);
    border-radius: 8px;
    padding: 0.65rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.83rem;
    color: var(--fint-slate);
  }

  .fint-context-item strong {
    color: var(--fint-navy);
    font-variant-numeric: tabular-nums;
  }

  /* Responsive KPI Grid */
  .fint-kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.25rem 0 1.15rem 0;
    width: 100%;
  }

  .fint-kpi-card {
    background-color: var(--fint-surface);
    border: 1px solid var(--fint-border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 41, 66, 0.04);
    min-width: 0;
  }

  .fint-kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--fint-muted);
    margin-bottom: 0.35rem;
  }

  .fint-kpi-value {
    font-size: clamp(1.15rem, 1.5vw, 1.45rem);
    font-weight: 700;
    color: var(--fint-navy);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
    overflow-wrap: anywhere;
  }

  .fint-kpi-sub {
    font-size: 0.75rem;
    color: var(--fint-slate);
    margin-top: 0.3rem;
  }

  /* Section Headings & Cards */
  .fint-section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--fint-navy);
    margin: 1rem 0 0.2rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--fint-border);
  }

  .fint-section-caption {
    font-size: 0.82rem;
    color: var(--fint-muted);
    margin: 0.2rem 0 0.65rem 0;
  }

  .fint-summary-card {
    background-color: var(--fint-blue-soft);
    border: 1px solid #BFDBFE;
    border-left: 4px solid var(--fint-blue);
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 1rem;
  }

  .fint-summary-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
  }

  .fint-summary-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--fint-blue);
  }

  .fint-summary-text {
    margin: 0;
    font-size: 0.94rem;
    line-height: 1.5;
    color: var(--fint-navy);
    font-weight: 500;
  }

  .fint-action-list {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    margin: 0.5rem 0 1.1rem 0;
  }

  .fint-action-card {
    background-color: var(--fint-surface);
    border: 1px solid var(--fint-border);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    box-shadow: 0 1px 2px rgba(15, 41, 66, 0.03);
  }

  .fint-action-index {
    flex: 0 0 auto;
    width: 1.55rem;
    height: 1.55rem;
    border-radius: 999px;
    background-color: var(--fint-navy);
    color: #FFFFFF;
    font-size: 0.76rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 0.1rem;
  }

  .fint-action-body {
    min-width: 0;
    flex: 1 1 auto;
  }

  .fint-action-tag {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.12rem 0.48rem;
    border-radius: 4px;
    margin-bottom: 0.3rem;
  }

  .fint-tag-reduce {
    background-color: #FEF2F2;
    color: #B91C1C;
    border: 1px solid #FECACA;
  }

  .fint-tag-increase {
    background-color: var(--fint-teal-soft);
    color: var(--fint-teal);
    border: 1px solid #99F6E4;
  }

  .fint-tag-hold {
    background-color: #F1F5F9;
    color: var(--fint-slate);
    border: 1px solid var(--fint-border);
  }

  .fint-action-text {
    margin: 0;
    font-size: 0.89rem;
    line-height: 1.48;
    color: var(--fint-navy);
    overflow-wrap: anywhere;
  }

  /* Navigation Tabs */
  [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--fint-border);
    overflow-x: auto;
    overflow-y: hidden;
    flex-wrap: nowrap !important;
    scrollbar-width: thin;
  }

  [data-baseweb="tab"] {
    white-space: nowrap;
    font-weight: 600;
    font-size: 0.88rem;
    color: var(--fint-slate);
    padding: 0.55rem 0.9rem;
    border-radius: 6px 6px 0 0;
  }

  [data-baseweb="tab"][aria-selected="true"] {
    color: var(--fint-blue) !important;
    background-color: var(--fint-surface);
  }

  /* Containers for Tables and Charts */
  [data-testid="stDataFrame"],
  [data-testid="stTable"] {
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: auto !important;
    border: 1px solid var(--fint-border);
    border-radius: 8px;
    background-color: var(--fint-surface);
  }

  [data-testid="stPlotlyChart"] {
    width: 100% !important;
    max-width: 100% !important;
    overflow: hidden;
    background-color: var(--fint-surface);
    border: 1px solid var(--fint-border);
    border-radius: 10px;
    padding: 0.35rem 0.5rem 0.25rem 0.5rem;
    box-sizing: border-box;
  }

  /* Laptop (1024px) */
  @media (max-width: 1199px) {
    [data-testid="stMainBlockContainer"],
    .main .block-container {
      padding: 1.25rem 1.35rem 2.25rem 1.35rem !important;
    }

    .fint-kpi-grid {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }
  }

  /* Tablet (768px) */
  @media (max-width: 900px) {
    [data-testid="stMainBlockContainer"],
    .main .block-container {
      padding: 1rem 1rem 2rem 1rem !important;
    }

    .fint-kpi-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    [data-testid="stHorizontalBlock"] {
      flex-wrap: wrap !important;
      gap: 0.85rem !important;
    }

    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      flex: 1 1 100% !important;
      width: 100% !important;
      min-width: 100% !important;
    }
  }

  /* Mobile (390px) */
  @media (max-width: 599px) {
    [data-testid="stMainBlockContainer"],
    .main .block-container {
      padding: 0.8rem 0.75rem 1.75rem 0.75rem !important;
    }

    .fint-header {
      padding: 0.95rem 1rem;
    }

    .fint-kpi-grid {
      grid-template-columns: 1fr;
      gap: 0.65rem;
    }

    .fint-context-strip {
      padding: 0.6rem 0.8rem;
      gap: 0.45rem 0.9rem;
      font-size: 0.78rem;
    }

    [data-baseweb="tab"] {
      font-size: 0.8rem;
      padding: 0.45rem 0.65rem;
    }
  }
</style>
"""


def inject_fintech_styles() -> None:
    """Inject responsive fintech CSS theme and media queries."""
    st.markdown(_FINTECH_CSS, unsafe_allow_html=True)


def render_app_header() -> None:
    """Render the fintech application header, badges, and simulated-data notice."""
    inject_fintech_styles()
    st.markdown(
        """
        <div class="fint-header">
          <div class="fint-header-top">
            <span class="fint-eyebrow">India Equity Mutual Funds · Portfolio Analytics</span>
            <div class="fint-badges">
              <span class="fint-badge fint-badge-sim">Simulated Holdings Dataset</span>
              <span class="fint-badge">Deterministic Advisory Prototype</span>
            </div>
          </div>
          <h1 class="fint-title">Mutual Fund Portfolio Overlap &amp; Rebalancing Agent</h1>
          <p class="fint-subtitle">
            Evaluate look-through stock overlap, sector concentration, and policy-guided
            rebalancing allocations across Indian mutual fund schemes.
          </p>
        </div>
        <div class="fint-disclosure-bar">
          <strong>Important Disclosure:</strong> Holdings loaded from
          <code>data/simulated_mf_holdings.csv</code> are <strong>synthetic</strong> and reflect
          partial top-holding disclosures only. Outputs are for educational evaluation, do not
          guarantee returns, and exclude capital gains tax and exit loads.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str | None = None) -> None:
    """Render a consistent bordered section heading with optional caption."""
    safe_title = html.escape(title)
    st.markdown(f'<div class="fint-section-title">{safe_title}</div>', unsafe_allow_html=True)
    if caption:
        safe_caption = html.escape(caption)
        st.markdown(
            f'<div class="fint-section-caption">{safe_caption}</div>',
            unsafe_allow_html=True,
        )


def render_active_context_bar(
    selected_fund_ids: list[str],
    invested_amounts: Mapping[str, float],
    risk_profile: str,
    max_overlap_pct: float,
) -> None:
    """Render a compact responsive summary of active portfolio inputs."""
    total_capital = sum(max(0.0, float(v)) for v in invested_amounts.values())
    safe_profile = html.escape(risk_profile.title())
    st.markdown(
        f"""
        <div class="fint-context-strip">
          <span class="fint-context-item">Funds Selected: <strong>{len(selected_fund_ids)}</strong></span>
          <span class="fint-context-item">Total Capital: <strong>INR {total_capital:,.0f}</strong></span>
          <span class="fint-context-item">Risk Profile: <strong>{safe_profile}</strong></span>
          <span class="fint-context-item">Base Overlap Cap: <strong>{max_overlap_pct:.0f}%</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_controls(
    funds_df: pd.DataFrame,
    agent: RebalancingAgent,
) -> tuple[list[str], dict[str, float], str, float]:
    """Render sidebar inputs for fund selection, invested amounts, and risk policy."""
    st.sidebar.markdown("### Portfolio Setup")

    fund_options = dict(zip(funds_df["fund_id"], funds_df["fund_name"]))
    category_map = dict(zip(funds_df["fund_id"], funds_df["category"]))
    all_fund_ids = list(fund_options.keys())
    default_selection = all_fund_ids[:3] if len(all_fund_ids) >= 3 else all_fund_ids

    selected_fund_ids = st.sidebar.multiselect(
        "1. Select Mutual Funds (min. 2)",
        options=all_fund_ids,
        default=default_selection,
        format_func=lambda fid: f"{fund_options[fid]} [{category_map[fid]}]",
    )

    invested_amounts: dict[str, float] = {}
    if selected_fund_ids:
        st.sidebar.markdown("#### 2. Invested Amounts (INR)")
        default_amounts = [45_000.0, 35_000.0, 20_000.0, 15_000.0]
        for idx, fid in enumerate(selected_fund_ids):
            fallback_val = default_amounts[idx] if idx < len(default_amounts) else 25_000.0
            amount = st.sidebar.number_input(
                f"{fund_options[fid]} ({fid})",
                min_value=0.0,
                value=fallback_val,
                step=5_000.0,
                format="%.2f",
                key=f"invested_amount_{fid}",
            )
            invested_amounts[fid] = float(amount)

        total_entered = sum(invested_amounts.values())
        st.sidebar.caption(f"Total Entered Capital: **INR {total_entered:,.2f}**")

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### 3. Advisory Risk Policy")
    risk_profile = st.sidebar.selectbox(
        "Risk Profile",
        options=["conservative", "moderate", "aggressive"],
        index=1,
        format_func=str.title,
    )

    max_overlap_pct = float(
        st.sidebar.slider(
            "Base Max Pairwise Overlap (%)",
            min_value=0.0,
            max_value=100.0,
            value=30.0,
            step=1.0,
        )
    )

    policy: RiskProfilePolicy = agent.get_policy(risk_profile)
    effective_overlap = min(100.0, max_overlap_pct * policy.overlap_threshold_multiplier)
    with st.sidebar.expander(f"Active {risk_profile.title()} Policy Limits"):
        st.caption(
            f"- Effective Overlap Limit: **{effective_overlap:.1f}%**\n"
            f"- Max Sector Exposure: **{policy.max_sector_exposure_pct:.1f}%**\n"
            f"- Max Single-Stock Exposure: **{policy.max_stock_exposure_pct:.1f}%**\n"
            f"- Max Single-Fund Weight: **{policy.max_single_fund_weight_pct:.1f}%**\n"
            f"- Min Fund Floor: **{policy.min_fund_weight_pct:.1f}%**"
        )

    return selected_fund_ids, invested_amounts, risk_profile, max_overlap_pct


def render_portfolio_kpis(report: PortfolioOverlapReport) -> None:
    """Render responsive CSS-grid KPI cards from a ``PortfolioOverlapReport``."""
    total_invested = (
        float(report.fund_allocations["invested_amount"].sum())
        if not report.fund_allocations.empty
        else 0.0
    )

    max_off_diag_overlap = 0.0
    if not report.overlap_matrix.empty and len(report.overlap_matrix) > 1:
        matrix = report.overlap_matrix.to_numpy()
        off_diag = [
            float(matrix[i, j])
            for i in range(len(matrix))
            for j in range(len(matrix))
            if i != j
        ]
        if off_diag:
            max_off_diag_overlap = max(off_diag)

    tracked_coverage = (
        float(report.stock_exposure["portfolio_exposure_pct"].sum())
        if not report.stock_exposure.empty
        else 0.0
    )

    top_sector_label = "N/A"
    if not report.sector_exposure.empty:
        top_row = report.sector_exposure.iloc[0]
        top_sector_label = f"{top_row['sector']} ({float(top_row['portfolio_exposure_pct']):.1f}%)"

    cards = [
        ("Total Capital", f"INR {total_invested:,.0f}", f"{len(report.selected_fund_ids)} selected schemes"),
        ("Max Pairwise Overlap", f"{max_off_diag_overlap:.2f}%", "Sum of min common weights"),
        ("Overlapping Stocks", f"{len(report.common_holdings)}", "Held in 2+ selected funds"),
        ("Tracked Coverage", f"{tracked_coverage:.2f}%", "Disclosed holdings share"),
        ("Leading Sector", top_sector_label, "Within tracked holdings"),
    ]

    card_html = "".join(
        f'<div class="fint-kpi-card">'
        f'<div class="fint-kpi-label">{html.escape(label)}</div>'
        f'<div class="fint-kpi-value">{html.escape(value)}</div>'
        f'<div class="fint-kpi-sub">{html.escape(sub)}</div>'
        "</div>"
        for label, value, sub in cards
    )
    st.markdown(f'<div class="fint-kpi-grid">{card_html}</div>', unsafe_allow_html=True)


def render_rebalancing_summary_and_actions(
    recommendation: RebalancingRecommendation,
    risk_profile: str,
) -> None:
    """Render advisory summary card and scannable action cards."""
    safe_summary = html.escape(recommendation.summary)
    safe_profile = html.escape(risk_profile.title())
    st.markdown(
        f"""
        <div class="fint-summary-card">
          <div class="fint-summary-header">
            <span class="fint-summary-label">Advisory Summary</span>
            <span class="fint-badge">{safe_profile} Profile</span>
          </div>
          <p class="fint-summary-text">{safe_summary}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_header(
        "Recommended Rebalancing Actions",
        "Each action identifies the scheme, exact allocation change, and quantitative rationale.",
    )
    action_cards: list[str] = []
    for idx, action in enumerate(recommendation.suggested_actions, start=1):
        lowered = action.lower()
        if lowered.startswith("reduce"):
            tag_class, tag_label = "fint-tag-reduce", "Reduce"
        elif lowered.startswith("increase"):
            tag_class, tag_label = "fint-tag-increase", "Increase"
        else:
            tag_class, tag_label = "fint-tag-hold", "Hold"

        action_cards.append(
            f'<div class="fint-action-card">'
            f'<span class="fint-action-index">{idx}</span>'
            f'<div class="fint-action-body">'
            f'<span class="fint-action-tag {tag_class}">{tag_label}</span>'
            f'<p class="fint-action-text">{html.escape(action)}</p>'
            "</div>"
            "</div>"
        )
    st.markdown(
        f'<div class="fint-action-list">{"".join(action_cards)}</div>',
        unsafe_allow_html=True,
    )


def format_stock_exposure_for_display(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Format stock exposure DataFrame for readable Streamlit table display."""
    if stock_df.empty:
        return pd.DataFrame()

    display_df = stock_df.copy()
    if "fund_holding_weights_pct" in display_df.columns:
        display_df["Fund-Level Weights (%)"] = display_df[
            "fund_holding_weights_pct"
        ].map(
            lambda m: ", ".join(f"{fid}: {w:.2f}%" for fid, w in sorted(m.items()))
            if isinstance(m, dict)
            else ""
        )

    rename_map = {
        "stock_symbol": "Symbol",
        "company_name": "Company",
        "sector": "Sector",
        "portfolio_exposure_pct": "Portfolio Exposure (%)",
        "fund_count": "Funds Holding",
    }
    ordered_cols = [
        "Symbol",
        "Company",
        "Sector",
        "Funds Holding",
        "Fund-Level Weights (%)",
        "Portfolio Exposure (%)",
    ]
    display_df = display_df.rename(columns=rename_map)
    available_cols = [col for col in ordered_cols if col in display_df.columns]
    result = display_df[available_cols].copy()
    if "Portfolio Exposure (%)" in result.columns:
        result["Portfolio Exposure (%)"] = result["Portfolio Exposure (%)"].map(
            lambda v: round(float(v), 2)
        )
    return result


def build_allocation_comparison_df(
    report: PortfolioOverlapReport,
    recommendation: RebalancingRecommendation,
) -> pd.DataFrame:
    """Combine current fund allocations with agent target allocations for display."""
    if report.fund_allocations.empty or not recommendation.target_allocations:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, row in report.fund_allocations.iterrows():
        fid = str(row["fund_id"])
        current_pct = float(row["allocation_pct"])
        current_amt = float(row["invested_amount"])
        target_pct = float(recommendation.target_allocations.get(fid, current_pct))
        target_amt = float(recommendation.target_amounts.get(fid, current_amt))
        rows.append(
            {
                "fund_id": fid,
                "fund_name": str(row.get("fund_name", fid)),
                "current_pct": round(current_pct, 2),
                "target_pct": round(target_pct, 2),
                "delta_pct": round(target_pct - current_pct, 2),
                "current_amount": round(current_amt, 2),
                "target_amount": round(target_amt, 2),
                "delta_amount": round(target_amt - current_amt, 2),
            }
        )
    return pd.DataFrame(rows)


def render_diagnostic_notes(notes: list[str]) -> None:
    """Render diagnostic notes produced by ``PortfolioAnalyzer``."""
    if not notes:
        return
    with st.expander("Portfolio Diagnostic Notes & Data Caveats", expanded=True):
        for note in notes:
            st.markdown(f"- {note}")


def render_agent_warnings(warnings: list[str]) -> None:
    """Render advisory and data-completeness warnings from ``RebalancingAgent``."""
    if not warnings:
        return
    render_section_header(
        "Warnings & Regulatory Disclosures",
        "Data completeness notes and prototype limitations.",
    )
    for warning in warnings:
        st.warning(warning)
