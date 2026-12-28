# Alpha Capital Intelligence

**A quantitative research and market-screening toolkit for Indian equities.**

Alpha Capital Intelligence brings together systematic stock screening, technical and fundamental factor analysis, market-regime research, and historical strategy evaluation for the NSE universe. It is designed to help researchers narrow a broad market universe into structured, explainable research candidates.

The project combines rule-based technical methods, cross-sectional factor rankings, statistical features, and machine-learning-assisted classification. It produces research outputs and alerts; it does not place orders or operate as a live trading system.

## Overview

The repository brings together several complementary research workflows:

- **Market screening** — analyse NSE equities using trend, momentum, volatility, volume, price-pattern and machine-learning features.
- **SEPA and VCP analysis** — identify stocks that satisfy the Minervini trend template and evaluate volatility contraction patterns.
- **Factor research** — rank securities using momentum, alpha, beta, volatility, quality, value, dual-momentum and multi-factor measures.
- **Quantitative signal research** — calculate cross-sectional factor features, Lorentzian-distance KNN scores, triple-barrier labels and purged walk-forward splits.
- **Market-regime analysis** — classify broad market conditions and use regime probabilities to inform a multi-strategy selection framework.
- **Fundamental screening** — produce a quarterly cross-sectional ranking from available financial-statement and valuation data.
- **Market and sector context** — examine sector/index relative strength and include market-wide FII/FPI and DII cash-market flow context.
- **Backtesting and portfolio research** — evaluate historical signals and portfolio rules, and generate reports for review.

## Research modules

### Technical screening

The extended scanner evaluates daily OHLCV data with technical and price-action features, including:

| Research area | Examples |
|---|---|
| Trend | SMA/EMA relationships, trend structure, market phase |
| Momentum | RSI, CCI, MACD, MFI and momentum measures |
| Volatility | ATR, Bollinger Bands, Keltner Channels, TTM Squeeze, NR4/NR7 |
| Volume | Relative volume, volume spikes and volume-spread analysis |
| Price patterns | Inside bars, swing structure, breakouts and candlestick patterns |
| Levels | Support/resistance and Fibonacci retracement levels |
| Statistical / ML | Lorentzian-distance KNN classification and cross-sectional factor ranks |

The scanner also calculates market-quality features such as traded value, relative volume, up-volume/down-volume, Amihud-style illiquidity and a local-linear-trend Kalman estimate. A minimum average traded-value threshold is used as a screening eligibility check; it is not a guarantee of executable liquidity.

A shared conviction-selection stage ranks eligible directional candidates using forecast strength, directional consensus, Kalman, volume-pressure and liquidity measures. Its composite score is a ranking heuristic, **not a calibrated probability of success or expected return**.

### Minervini SEPA and VCP

The project includes a Minervini-inspired SEPA trend-template implementation and a VCP pattern detector. The trend template evaluates long-term moving-average structure, price position, 52-week range and relative-strength conditions. VCP analysis examines successive contractions, volatility tightening, volume behaviour, base length and proximity to the 52-week high.

These are technical screening rules. Passing a screen is not a recommendation to buy and does not establish that a breakout will occur.

### Factor and cross-sectional research

The factor-ranking tool supports the following research dimensions:

| Factor | General interpretation |
|---|---|
| Alpha | Regression-based excess return relative to the Nifty 50 benchmark |
| Beta | Sensitivity to benchmark returns |
| Momentum | Intermediate- and longer-horizon price momentum |
| Low volatility | Lower realised return volatility |
| Quality | Profitability, leverage and earnings-related measures |
| Value | Earnings, book-value, sales and dividend-yield measures |
| Dual momentum | Absolute and relative momentum conditions |
| Multifactor | Composite of momentum, quality, value and low-volatility ranks |

The daily quant-research utilities also calculate 21-, 63- and 126-session momentum, short-term reversal, trend t-statistic, realised volatility, downside volatility and Amihud-style illiquidity. Cross-sectional ranks are assigned using observations from a common as-of session.

The repository includes Lorentzian-distance KNN scoring, triple-barrier event labels and a purged walk-forward split utility. These are research components; their presence does not imply that every model is used in every scanner or that a strategy has passed out-of-sample validation.

### Market-regime research

The regime scanner uses a Gaussian Mixture Model-based market-state detector and a strategy meta-controller. Its strategy library includes momentum, mean-reversion, volatility-expansion and defensive approaches. The selection and sizing layer uses generated signals, regime-conditioned allocations and risk-per-trade inputs to form candidate outputs.

Regime classifications are model estimates and can be unstable as market conditions change. They should be reviewed alongside the underlying data and model diagnostics.

### Quarterly fundamental research

The quarterly fundamental screen ranks a selected NSE universe using five dimensions:

| Dimension | Current composite weight |
|---|---:|
| Profitability | 25% |
| Growth | 25% |
| Financial safety | 20% |
| Value | 15% |
| Piotroski-inspired financial strength | 15% |

Inputs include profitability and margin measures, revenue/EPS growth, cash-flow and accrual measures, leverage and liquidity indicators, valuation multiples and a nine-signal Piotroski-inspired score. Inputs are converted to cross-sectional percentile ranks; sector-relative ranks are used where the sector sample is sufficiently large, with a universe-level fallback for smaller groups.

Missing observations are not silently treated as zero. Stocks must meet a minimum data-coverage requirement to be included. The weights are research heuristics rather than empirically established optimal weights. The current implementation does not provide a complete bank- or insurer-specific scorecard.

### Institutional-flow and sector context

The extended scan attempts to retrieve NSE cash-market FII/FPI and DII activity and maintain a local history. These values describe **market-wide flows**; they are not stock-specific institutional purchases, ownership changes or evidence of flows into an individual security.

The sector-rotation module compares NSE market-cap, sectoral and thematic/strategy indices with the Nifty 50 benchmark using relative-strength analysis.

## Installation

### Requirements

- Python 3.10 or later
- Git
- Packages listed in [requirements.txt](requirements.txt)

Create an environment and install dependencies:

~~~bash
git clone https://github.com/TirthM21/AlphaCapital-Intelligence.git
cd AlphaCapital-Intelligence

python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

## Running the tools

Run commands from the repository root.

### Extended market scanner

~~~bash
# Scan the full NSE universe
python run_extended_scan.py --full

# Run a test scan
python run_extended_scan.py --test
~~~

The scanner writes timestamped TXT, JSON and PDF reports under data/reports/. The full-universe workflow is also configured to run through GitHub Actions on weekdays.

### Factor rankings

~~~bash
python run_factor_ranking.py --factor momentum --index "NIFTY 500" --symbols 50
python run_factor_ranking.py --factor quality --index "NIFTY 100" --symbols 30
python run_factor_ranking.py --factor multifactor --index "NIFTY 500" --symbols 50
~~~

Available factor names: alpha, momentum, volatility, beta, quality, value, dual_momentum and multifactor.

### Market-regime scanner

~~~bash
python run_regime_scan.py
~~~

### Quarterly fundamental screen

~~~bash
# Default universe: NIFTY 500
python run_quarterly_fundamentals.py

# Select another supported index
python run_quarterly_fundamentals.py --index "NIFTY 200"

# Small test run
python run_quarterly_fundamentals.py --test
~~~

The fundamental workflow creates PDF, CSV and JSON outputs in data/reports/fundamentals/.

### Backtesting and market context

~~~bash
# Portfolio backtest
python run_advanced_backtest.py --days 365 --nifty

# Backtest a selected index
python run_advanced_backtest.py --days 365 --index "NIFTY MIDCAP 100" --symbols 50

# Historical VCP scan
python run_vcp_backtest.py --index "NIFTY 50" --days_ago 30

# Sector and index rotation analysis
python run_sector_analysis.py --export
~~~

## Automated workflows

The repository includes GitHub Actions workflows for scheduled research runs and manually triggered jobs.

| Workflow | Schedule | Purpose |
|---|---|---|
| Extended market scan | Weekdays | Full-universe scan, report artifacts and optional Telegram notification |
| Factor rankings | Monthly | Alpha, momentum and low-volatility rankings |
| Quarterly fundamental screen | 15 February, May, August and November | Fundamental ranking for the NIFTY 500 universe |

The quarterly workflow can also be started manually with a selected index. Generated reports are uploaded as workflow artifacts. Scheduled execution depends on GitHub Actions availability, data-provider access and successful completion of the workflow.

## Telegram notifications

Telegram delivery is optional. Configure the following repository secrets for GitHub Actions, or environment variables for a local run:

~~~env
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
~~~

Never commit credentials or tokens to the repository. Notifications are sent only when the relevant workflow runs and the Telegram API request succeeds.

## Data sources and outputs

Market prices and company fundamentals are primarily retrieved through Yahoo Finance via yfinance. NSE endpoints are used for selected market-universe and institutional-flow data. Availability, symbol coverage, statement labels and update timing can vary by security and provider.

Typical outputs include:

- Timestamped market-scan reports in TXT, JSON and PDF formats.
- Factor-ranking CSV reports.
- Quarterly fundamental-ranking reports in PDF, CSV and JSON formats.
- Backtest summaries and portfolio-curve data.
- Sector-rotation reports.
- A persisted CSV history of market-wide FII/FPI and DII flows.

Generated data and reports are stored under data/; they are not all committed to version control.

## Repository layout

~~~text
.
├── .github/workflows/       # Scheduled and manually triggered workflows
├── data/                    # Cached market context and generated reports
├── docs/                    # Research notes and methodology references
├── src/
│   ├── analysis/            # Factor, regime, backtest and portfolio analysis
│   ├── data/                # Market data, universe and cache utilities
│   ├── notifications/       # Telegram reporting
│   └── screening/           # Technical, quant and fundamental screening
├── tests/                   # Unit tests
├── run_extended_scan.py
├── run_factor_ranking.py
├── run_regime_scan.py
├── run_quarterly_fundamentals.py
├── run_advanced_backtest.py
├── run_vcp_backtest.py
└── run_sector_analysis.py
~~~

## Testing

Run the test suite from the repository root:

~~~bash
python -m pytest
~~~

The GitHub Actions Trading Logic Tests workflow also runs the repository's unit tests. Tests validate covered code paths; they do not establish live-market profitability, reliable third-party data availability or successful delivery of every scheduled notification.

## Research references

The following foundational papers inform parts of the factor and fundamental research implemented or evaluated in this project. They are references for methodology, not evidence that the repository reproduces each paper's complete portfolio construction.

| Paper | Research area |
|---|---|
| Piotroski (2000), [Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers](https://www.ivey.uwo.ca/media/3775523/value_investing_the_use_of_historical_financial_statement_information.pdf) | Financial-statement strength |
| Sloan (1996), [Do Stock Prices Fully Reflect Information in Accruals and Cash Flows About Future Earnings?](https://www.cuhk.edu.hk/acy2/workshop/June2009Wasley/1996TAR%29.pdf) | Accruals and earnings quality |
| Novy-Marx (2013), [The Other Side of Value: The Gross Profitability Premium](https://www.nber.org/papers/w15940) | Gross profitability |
| Fama and French (2015), [A Five-Factor Asset Pricing Model](https://doi.org/10.1016/j.jfineco.2014.10.010) | Equity factor models |
| Daniel and Moskowitz (2016), [Momentum Crashes](https://www.nber.org/papers/w20439) | Momentum risk |
| DeMiguel, Garlappi and Uppal (2009), [Optimal Versus Naive Diversification](https://doi.org/10.1093/rfs/hhm075) | Portfolio construction and estimation error |
| Bailey and López de Prado (2014), [The Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) | Backtest selection bias |
| Bailey et al. (2015), [The Probability of Backtest Overfitting](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253) | Backtest overfitting |

## Research limitations

- Yahoo Finance data is not a guaranteed point-in-time financial-statement database. Historical statements and company metadata may be revised, incomplete or inconsistently labelled.
- The fundamental screen is a cross-sectional research ranking, not a survivorship-bias-free historical portfolio backtest.
- Historical universe membership, delisted securities, corporate actions, transaction costs, slippage and market impact must be considered when evaluating strategy performance.
- Daily OHLCV bars do not reveal the intraday path of prices; event labels and simulated fills therefore require explicit assumptions.
- Model scores and composite ranks are not calibrated probabilities, guaranteed forecasts or investment recommendations.
- The project does not execute trades.

## Disclaimer

Alpha Capital Intelligence is provided for research and educational purposes. It is not investment advice, a recommendation to buy or sell securities, or a trading or execution service. Market investments involve risk, and historical analysis does not guarantee future results. Verify source data, assumptions and outputs independently before making investment decisions.
