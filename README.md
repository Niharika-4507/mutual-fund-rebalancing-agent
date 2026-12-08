
# Mutual Fund Portfolio Overlap & Rebalancing Agent

An interactive Python and Streamlit application for analyzing stock-level and sector-level portfolio exposure across Indian mutual funds and generating deterministic, risk-policy-based rebalancing recommendations.

> **Data and advice disclaimer:** Every value in the bundled holdings dataset is simulated. The application does not fetch live mutual fund data. Its outputs are intended for educational and prototyping purposes only. They are not investment advice and do not guarantee returns.

## Features

- **Simulated Indian mutual fund holdings:** Loads and validates the bundled `data/simulated_mf_holdings.csv` dataset.
- **Fund allocation normalization:** Converts entered investment amounts into each selected fund's fraction and percentage of total invested capital.
- **Look-through stock exposure:** Calculates each fund's contribution to overall stock exposure using fund allocation weights and disclosed stock holding percentages.
- **Common stock holdings:** Identifies stocks appearing in at least two selected funds and displays their fund-level weights and overall portfolio exposure.
- **Pairwise overlap matrix:** Calculates overlap between fund pairs using the sum of minimum disclosed holding weights for shared stocks.
- **Sector exposure and concentration analysis:** Aggregates stock exposures by sector and evaluates sector, stock, and individual-fund concentration.
- **PortfolioOverlapReport:** Consolidates selected funds, fund allocations, overlap matrix, common holdings, weighted stock exposure, sector exposure, and diagnostic notes.
- **Risk-profile-based recommendations:** Supports Conservative, Moderate, and Aggressive policies with different overlap tolerances, exposure limits, allocation bounds, and rebalancing strengths.
- **Allocation constraints:** Enforces policy-based minimum and maximum fund weights, redistributes excess to eligible selected funds, and preserves total capital when the constraints are feasible.
- **Before/after visualizations:** Uses Plotly charts to compare current and suggested fund allocations and sector exposures.
- **Interactive Streamlit dashboard:** Allows users to select funds, enter investment amounts, choose risk profiles, configure overlap thresholds, and explore portfolio insights.

## Calculation Methodology

### 1. Normalize portfolio allocations

Each selected fund's investment amount is divided by the total portfolio investment.

\[
a_f = \frac{A_f}{\sum_f A_f}
\]

Where:
- \(A_f\) = amount invested in fund \(f\)
- \(a_f\) = normalized allocation weight of fund \(f\)

The resulting allocation weights sum to 1 (100%).

### 2. Calculate weighted stock exposure

For each disclosed stock in a selected fund:

\[
E_{s,f} = a_f \times w_{s,f}
\]

Where:
- \(a_f\) = portfolio allocation weight of fund \(f\)
- \(w_{s,f}\) = disclosed holding weight of stock \(s\) in fund \(f\)
- \(E_{s,f}\) = that fund's contribution to the stock's overall portfolio exposure

The total portfolio exposure to a stock is:

\[
E_s = \sum_f E_{s,f}
\]

Contributions from the same stock across funds are aggregated.

### 3. Identify common holdings and pairwise overlap

A stock is considered a common holding when it appears in at least two selected funds.

For funds A and B, pairwise overlap is:

\[
Overlap(A,B) = \sum_s \min(w_{s,A}, w_{s,B})
\]

The calculation considers shared disclosed stocks and uses fund-level holding weights.

### 4. Calculate sector exposure

Aggregated stock exposures are grouped by sector.

\[
SectorExposure_k = \sum_{s \in k} E_s
\]

This provides the portfolio's tracked exposure to each sector based on the available dataset.

### 5. Generate rebalancing recommendations

The rebalancing agent evaluates:
- Pairwise fund overlap
- Sector concentration
- Individual stock concentration
- Single-fund allocation concentration
- Active risk-profile policy limits

It identifies higher-pressure allocations as reduction candidates and distributes adjustments among eligible selected funds while respecting configured allocation bounds.

The recommendation engine uses deterministic, rule-based calculations. It does not use a language model or external AI API.

**Data coverage note:** The dataset contains partial holdings disclosures. Undisclosed holdings are excluded rather than treated as known zero exposure. Therefore, calculated exposure and overlap describe tracked disclosures only and may not represent complete fund portfolios.

## Risk Profiles

The following are the default policy settings implemented in `src/agent/rebalancing_agent.py`. The overlap multiplier is applied to the user-selected maximum pairwise overlap threshold.

| Profile | Overlap multiplier | Max sector exposure | Max stock exposure | Max single-fund weight | Min fund weight | Rebalancing strength |
|---|---:|---:|---:|---:|---:|---:|
| Conservative | 0.60x | 25% | 8% | 45% | 5% | 0.60 |
| Moderate | 0.85x | 35% | 12% | 55% | 5% | 0.40 |
| Aggressive | 1.25x | 45% | 18% | 70% | 5% | 0.25 |

These are deterministic prototype policies, not personalized suitability assessments.

If the selected fund count cannot satisfy the policy's minimum and maximum allocation bounds while preserving a 100% total allocation, the agent reports that the constraints are infeasible rather than returning an allocation that violates them.

## Project Architecture

```text
Mutual/
├── app.py                              # Streamlit entry point and dashboard orchestration
├── requirements.txt                    # Project dependencies
├── README.md
├── data/
│   ├── __init__.py
│   ├── holdings_loader.py              # CSV loading and schema validation
│   └── simulated_mf_holdings.csv       # Simulated Indian mutual fund holdings
├── src/
│   ├── __init__.py
│   ├── exceptions.py                   # Domain-specific exceptions
│   ├── financial_calculations.py       # Allocation, stock, sector, and overlap calculations
│   ├── portfolio_analyzer.py           # PortfolioOverlapReport and analysis orchestration
│   ├── agent/
│   │   ├── __init__.py
│   │   └── rebalancing_agent.py        # Deterministic risk-policy rebalancing engine
│   └── ui/
│       ├── __init__.py
│       ├── charts.py                   # Plotly visualizations
│       └── components.py               # Reusable Streamlit UI components
└── tests/
    ├── __init__.py
    ├── test_financial_calculations.py
    ├── test_initial_setup.py
    ├── test_portfolio_analyzer.py
    └── test_rebalancing_agent.py
```

## Technology Stack

- **Python 3.14.6** — Application development
- **Streamlit** — Interactive dashboard
- **pandas** — Tabular data processing and calculations
- **NumPy** — Numerical operations
- **Plotly** — Interactive charts and visualizations
- **pytest** — Automated testing

The recommendation engine is deterministic and rule-based. No LLM, model API, or live market-data integration is included.

## Installation and Setup

### 1. Clone the repository

```powershell
git clone <YOUR_PUBLIC_GITHUB_REPOSITORY_URL>
cd Mutual
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the application

```powershell
streamlit run app.py
```

The application will be available at the local URL displayed in the terminal, typically:

`http://localhost:8501`

### 6. Run automated tests

```powershell
python -m pytest -v
```

## Limitations

- **Simulated data only:** All fund names, stock holdings, weights, and values in the bundled dataset are simulated. No live mutual fund or market data is fetched.
- **Incomplete holdings:** The dataset represents partial holdings disclosures. Undisclosed holdings are excluded, so calculated exposure and overlap may not represent a fund's complete portfolio.
- **Prototype policies:** Rebalancing rules are transparent, deterministic examples. They do not account for an investor's complete financial circumstances or personal suitability.
- **No tax or exit-load modelling:** Capital gains tax, transaction costs, and exit loads are not calculated.
- **No return guarantees:** Recommendations do not predict or guarantee investment performance and must not be treated as real investment advice.

---

**Built with Python and Streamlit for educational and prototyping purposes.**
