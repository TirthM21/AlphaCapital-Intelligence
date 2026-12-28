# 🚀 Alpha Capital Intelligence: NSE India Quant Suite

> **A professional-grade systematic screening, factor analysis, and backtesting platform for the Indian Stock Market. Powered by Minervini's SEPA® methodology, NSE Factor Indices, Lorentzian ML classification, and automated risk management.**

---

## 📖 What This System Does

*   **Screens 2,250+ NSE Stocks Daily** via GitHub Actions with multi-layer ticker fallback (`.NS`, `-SM.NS`, `.BO`).
*   **Minervini SEPA® Trend Template**: 8-criteria filter identifying Phase 2 breakouts where institutional money is driving prices.
*   **Volatility Contraction Pattern (VCP)** detection: Finds 2-6 progressively tighter consolidations with volume dry-up before breakout.
*   **20+ Extended Technical Signals**: RSI, MACD, CCI, MFI, Keltner Channels, TTM Squeeze, Parabolic SAR, Aroon, Bollinger Bands, NR4/NR7, Inside Bars, Fibonacci retracements, candlestick patterns, VSA (Volume Spread Analysis), and higher-high/higher-low trend detection.
*   **Lorentzian ML Classification**: KNN-inspired distance-based momentum scoring for next-day direction prediction.
*   **NSE Factor Index Rankings**: Alpha 50, Momentum 30/50, Low Volatility 50, High Beta 50, Quality 30, Value, Dual Momentum, and Multifactor MQVLv — all per NSE Feb 2026 methodology.
*   **Sector Rotation Analysis**: Tracks institutional money flow across 15 NSE sectoral indices with Relative Strength slopes.
*   **Automated Regime Detection**: 7-layer probabilistic system using Gaussian Mixture Models (GMM) to identify market states (Bullish, Sideways, Volatile, Crisis).
*   **Adaptive Strategy Allocation**: Markov-inspired meta-controller that dynamically adjusts strategy weights (Momentum vs Mean Reversion) based on detected regime.
*   **High-Performance Batch Processing**: Optimized data layer with multi-threaded analysis and batch downloading for processing 2,250+ stocks in minutes.
*   **Detailed Signal Summaries**: Enhanced Telegram alerts with entry points, stop-losses, targets, and position sizing.

---

## 🏗️ System Architecture

```mermaid
graph TB
    subgraph "📥 Data Layer"
        A["NSE API<br/>(nse_fetcher.py)"]
        B["yfinance API<br/>(fetcher.py)"]
        C["Universe Fetcher<br/>(Nifty 50/100/200/500/Midcap)"]
        D["Market Data Cache<br/>(Pickle + JSON, same-day TTL)"]
        E["Git Storage<br/>(fundamentals_fetcher.py)"]
    end

    subgraph "🔬 Screening Engine"
        F["Phase Classifier<br/>(Weinstein 1-4)<br/>phase_indicators.py"]
        G["Minervini 8-Criteria<br/>Trend Template"]
        H["VCP Pattern Detector<br/>(2-6 contractions)"]
        I["Signal Engine<br/>(Buy/Sell scoring)"]
    end

    subgraph "📡 Extended Signals"
        J["RSI, MACD, CCI, MFI<br/>Keltner, Bollinger, ATR"]
        K["TTM Squeeze, PSAR<br/>NR4/NR7, Aroon"]
        L["Lorentzian Classifier<br/>(ML direction prediction)"]
        M["VSA Smart Money<br/>Candlestick Patterns"]
        N["Support/Resistance<br/>Fibonacci Levels"]
    end

    subgraph "📊 Factor Analysis Engine"
        O["Alpha / Beta<br/>(Jensen's Regression)"]
        P["Momentum Score<br/>(6m + 12m Z-Score)"]
        Q["Low Volatility<br/>(Inverse SD)"]
        R["Quality Score<br/>(ROE, D/E, EPS var)"]
        S["Value Score<br/>(E/P, B/P, S/P, DY)"]
        T["Dual Momentum<br/>(Absolute × Relative)"]
        U["Multifactor MQVLv<br/>(25% × 4 Factors)"]
    end

    subgraph "🧪 Strategy Simulation"
        V["Advanced Backtester<br/>(Market Regime Filter)"]
        W["Trailing Stop Engine<br/>(Breakeven + Peak)"]
        X["VCP Backtester<br/>(Signal → Forward Returns)"]
    end

    subgraph "📡 Output & Alerts"
        Y["Sector Rotation<br/>Reports"]
        Z["Factor Rankings<br/>(CSV Reports)"]
        AA["Telegram Bot<br/>Notifications"]
        AB["Position Manager<br/>(Stop + Profit Recs)"]
    end

    A & B --> C --> D
    B --> E
    D --> F --> G & H --> I
    D --> J & K & L & M & N
    D --> O & P & Q
    E --> R & S
    O & P & Q & R & S --> T & U
    I --> V --> W --> X
    J & K --> Y
    U --> Z
    I --> AA
    I --> AB
```

---

## 🔄 Daily Screening Pipeline

```mermaid
sequenceDiagram
    participant GH as GitHub Actions
    participant UF as Universe Fetcher
    participant YF as yfinance API
    participant MC as Market Cache
    participant SC as Screening Engine
    participant TG as Telegram Bot

    GH->>UF: Trigger daily scan (6 PM IST)
    UF->>UF: Load from cache or fetch fresh
    UF->>YF: Fetch 2,250+ NSE symbols

    loop For Each Stock
        SC->>MC: Check today's cache
        alt Cache Hit
            MC-->>SC: Return cached data
        else Cache Miss
            SC->>YF: Download 1y OHLCV (fallback: .NS → -SM.NS → .BO)
            YF-->>SC: Price data
            SC->>MC: Save to cache
        end
        SC->>SC: Phase Classification (SMA 50/150/200)
        SC->>SC: Minervini Trend Template (8 criteria)
        SC->>SC: VCP Detection (swing peaks/troughs)
        SC->>SC: Extended Signals (RSI, MACD, Keltner, TTM, etc.)
        SC->>SC: Lorentzian ML Score
        SC->>SC: VSA + Candlestick Patterns
    end

    SC->>SC: Rank by composite signal score
    SC->>TG: Send TOP BUY/SELL alerts
    SC->>GH: Save report to data/reports/
```

---

## 📊 NSE Factor Index Calculation Flow

```mermaid
flowchart LR
    subgraph "Input"
        A["1-Year<br/>Trailing Prices"]
        B["Benchmark<br/>(Nifty 50)"]
        C["Fundamentals<br/>(ROE, D/E, EPS, P/E, P/B)"]
    end

    subgraph "Price-Based Factors"
        D["Jensen's Alpha<br/>= annualised(intercept)"]
        E["Beta<br/>= regression slope"]
        F["Volatility<br/>= SD(log returns) × √252"]
        G["Momentum Ratio<br/>= Return / Volatility"]
    end

    subgraph "Z-Score Normalization (NSE)"
        H["Z = (x − μ) / σ"]
        I["Score = (1+Z) if Z≥0<br/>(1−Z)⁻¹ if Z<0"]
    end

    subgraph "Composite Indices"
        J["Alpha 50 / Alpha 30"]
        K["Momentum 30/50<br/>50% Z(MR12) + 50% Z(MR6)"]
        L["Low Vol 50/30<br/>Inverse SD ranked"]
        M["Dual Momentum<br/>abs(12m>0) × relative"]
        N["Quality 30/50<br/>⅓ ROE + ⅓ -D/E + ⅓ -EPSvar"]
        O["Value<br/>25% E/P + B/P + S/P + DY"]
        P["Multifactor MQVLv 50<br/>25% M + Q + V + LV"]
    end

    A --> D & E & F & G
    B --> D & E
    C --> N & O
    D & E & F & G --> H --> I
    I --> J & K & L & M
    N & O --> P
    I --> P
```

---

## 🧠 Minervini SEPA® Methodology

### The Trend Template (8 Criteria)
Buy signals only trigger when stocks pass all strict technical hurdles:

| # | Criterion | Description |
|---|-----------|-------------|
| 1 | **Price > 150 & 200 SMA** | Established long-term uptrend |
| 2 | **150 SMA > 200 SMA** | Moving averages in bullish alignment |
| 3 | **200 SMA trending up ≥ 1 month** | Verified via 20-day slope comparison |
| 4 | **50 SMA > 150 SMA** | Perfect cascading SMA configuration |
| 5 | **Price > 50 SMA** | Respecting short-term institutional support |
| 6 | **Price ≥ 30% above 52-week low** | Significant base has been built |
| 7 | **Price within 25% of 52-week high** | Near new highs, not overextended |
| 8 | **Confirmed Phase 2** (RS Slope ≥ +0.15) | Outperforming the Nifty 50 benchmark |

### Phase Classification (Stan Weinstein)

```mermaid
stateDiagram-v2
    [*] --> Phase1
    Phase1 --> Phase2: Breakout above 200 SMA + Volume
    Phase2 --> Phase3: 50 SMA flattening + Momentum decay
    Phase3 --> Phase4: Break below 200 SMA (Death Cross)
    Phase4 --> Phase1: Volatility contracts + Volume dries up

    Phase1: 🟡 Phase 1 — Base Building
    Phase2: 🟢 Phase 2 — Uptrend ⭐ BUY ZONE
    Phase3: 🟠 Phase 3 — Distribution (EXIT)
    Phase4: 🔴 Phase 4 — Downtrend (AVOID)
```

### Volatility Contraction Pattern (VCP)
The VCP Detector (`phase_indicators.py:detect_vcp_pattern`) finds Minervini's signature pattern:

```mermaid
flowchart LR
    A["Find Swing<br/>Peaks & Troughs"] --> B["Measure<br/>Drawdown %"]
    B --> C{"Each pullback<br/>smaller than<br/>previous?"}
    C -->|Yes| D["Check Volume<br/>Dry-Up"]
    D --> E{"Base 3-65<br/>weeks?"}
    E -->|Yes| F["VCP Quality<br/>Score (0-100)"]
    F --> G{"Score ≥ 50?"}
    G -->|Yes| H["✅ Valid VCP<br/>Watch for Breakout"]
    C -->|No| I["❌ Not VCP"]
```

**Quality factors scored**:
- Number of contractions (2-6) — 20 pts
- Volatility tightening quality — 30 pts
- Volume drying up during pullbacks — 20 pts
- Base length appropriate (3-65 weeks) — 10 pts
- Proximity to 52-week high — 20 pts

---

## ✨ Full Feature List

### 1. NSE Factor Index Rankings (8 Strategies)

| Factor | NSE Index | Methodology | Command |
|--------|-----------|-------------|---------|
| **Alpha** | Alpha 50, Alpha 30 | Jensen's Alpha vs Nifty 50 (1-year regression) | `--factor alpha` |
| **High Beta** | High Beta 50 | Regression slope vs Nifty 50 (β > 1 preferred) | `--factor beta` |
| **Low Volatility** | Low Vol 50/30 | Inverse of annualised SD of log-returns | `--factor volatility` |
| **Momentum** | Momentum 30/50 | 50% Z(MR12) + 50% Z(MR6), normalised | `--factor momentum` |
| **Dual Momentum** | Custom | Absolute (12m > 0?) × Relative (Momentum Score) | `--factor dual_momentum` |
| **Quality** | Quality 30/50 | ⅓ Z(ROE) + ⅓ −Z(D/E) + ⅓ −Z(EPS var) | `--factor quality` |
| **Value** | Value composite | 25% each: Z(E/P), Z(B/P), Z(S/P), Z(DivYield) | `--factor value` |
| **Multifactor** | MQVLv 50 | 25% Momentum + 25% Quality + 25% Value + 25% LowVol | `--factor multifactor` |

### 2. Extended Technical Signals (20+ indicators)

| Category | Indicators |
|----------|------------|
| **Momentum** | RSI (14), MFI (14), CCI (20), Lorentzian KNN Score |
| **Trend** | SMA (50/150/200), EMA (9/21), MACD (12/26/9), Parabolic SAR, Aroon |
| **Volatility** | Bollinger Bands, Keltner Channels, ATR (14), TTM Squeeze, NR4/NR7 |
| **Volume** | Volume Spike (>2x), VSA (Stopping Volume, No Demand, Effort vs Result) |
| **Price Pattern** | Inside Bar, Higher-High/Higher-Low, 52-Week Breakout |
| **Candlestick** | Bullish/Bearish Engulfing, Hammer, Shooting Star, Morning Star |
| **Levels** | Support/Resistance, Fibonacci Retracements (0.236–0.786) |
| **Divergence** | RSI Bullish/Bearish Divergence (40-day swing comparison) |
| **Crossovers** | Golden Cross, Death Cross, 9/21 EMA Cross |
| **AI / ML** | Lorentzian Classifier (weighted ensemble), Next Day Prediction |

### 3. Piped Scanners (Composite Setups)

| Pipe # | Setup Name | Trigger Conditions |
|--------|------------|-------------------|
| 1 | **High Volume Momentum Breakout** | Volume Breakout + RSI condition + 52-Week High |
| 2 | **VCP & Chart Pattern Setup** | VCP or Narrow Range + Support Zone |
| 3 | **Institutional Trend Setup** | Golden Cross + Lorentzian Bullish (>70) |
| 4 | **Mean Reversion Pivot** | RSI Divergence + Candlestick Reversal Pattern |

### 4. Sector Rotation Monitor
Tracks **15 NSE sectoral indices**:
Banking, IT, Pharma, Auto, FMCG, Metal, Realty, Energy, Infrastructure, PSU Bank, Financial Services, Media, Commodities, Services, Consumer Durables.

Scoring: `Score = 1M Perf + (RS Slope × 2) + Distance from 50 SMA`

### 5. Portfolio Intelligence
*   **Linear Stop-Loss Scaling**: Smoothly trails stops from breakeven (5%) to locked profit (40%+).
*   **Partial Profit Formula**: `Exit% = min(50, max(0, (gain - 15) × 2.5))`
*   **Phase 3/4 Warning System**: Alerts when holdings enter distribution or downtrend.
*   **Tax-Aware Filtering**: Excludes positions held > 1 year to preserve LTCG treatment.

### 6. Smart Caching Strategy (74% API Reduction)
*   **Price Data**: Same-day pickle cache at `data/market_cache/prices/`
*   **Signal Results**: Same-day JSON cache at `data/market_cache/signals/`
*   **Fundamentals**: Git-based repo with 7-day (earnings) / 90-day (standard) refresh.
*   **Universe Lists**: Daily pickle cache at `data/cache/`

---

## 🛠️ Main Tools & Commands

### 🧠 Adaptive Regime Scanner (`run_regime_scan.py`)
Fully adaptive system that changes strategy based on current market regime.
```bash
python run_regime_scan.py                           # Default scan (Nifty 200)
python run_regime_scan.py --test --index "NIFTY 50" # Test mode (20 stocks)
python run_regime_scan.py --full                    # Scan NIFTY 500 universe
```

### 📈 Primary Scanner (`run_extended_scan.py`)
The main engine for daily NSE screening with extended signals.
```bash
python run_extended_scan.py                         # Full NSE universe (default)
python run_extended_scan.py --test                  # Test scan (first 10)
python run_extended_scan.py --nifty                 # Nifty 50 only
python run_extended_scan.py --midcap                # Nifty Midcap 100
python run_extended_scan.py --smallcap              # Nifty Smallcap 100
python run_extended_scan.py --fno                   # F&O universe
python run_extended_scan.py --ipo                   # Recently listed IPOs
python run_extended_scan.py --index "NIFTY 200"     # Any specific index
python run_extended_scan.py --pipe 1                # High Volume Momentum Breakout
python run_extended_scan.py --pipe 2                # VCP & Chart Pattern Setup
python run_extended_scan.py --pipe 3                # Institutional Trend Setup
python run_extended_scan.py --pipe 4                # Mean Reversion Pivot
python run_extended_scan.py --backtest              # Include 30-day forward returns
python run_extended_scan.py --full                  # ALL NSE equities
```

### 📊 Factor Index Rankings (`run_factor_ranking.py`)
Rank stocks per official NSE factor index methodology.
```bash
python run_factor_ranking.py --factor alpha --index "NIFTY 500" --symbols 50
python run_factor_ranking.py --factor dual_momentum --index "NIFTY 200" --symbols 30
python run_factor_ranking.py --factor momentum --index "NIFTY MIDCAP 100" --symbols 50
python run_factor_ranking.py --factor volatility --index "NIFTY 500" --symbols 50
python run_factor_ranking.py --factor beta --index "NIFTY 500" --symbols 50
python run_factor_ranking.py --factor quality --index "NIFTY 100" --symbols 30
python run_factor_ranking.py --factor value --index "NIFTY 100" --symbols 30
python run_factor_ranking.py --factor multifactor --index "NIFTY 500" --symbols 50
```

### 🧪 Advanced Backtester (`run_advanced_backtest.py`)
Simulates portfolio performance with entry/exit logic.
```bash
python run_advanced_backtest.py --days 365 --nifty
python run_advanced_backtest.py --days 365 --index "NIFTY MIDCAP 100" --symbols 50
python run_advanced_backtest.py --days 730 --fno --symbols 100
```

### 📉 VCP Strategy Backtester (`run_vcp_backtest.py`)
Tests VCP+Trend Template signals from N days ago and measures forward returns.
```bash
python run_vcp_backtest.py --index "NIFTY 50" --days_ago 30
python run_vcp_backtest.py --full --test
```

### 🔄 Sector Rotation Analyzer (`run_sector_analysis.py`)
```bash
python run_sector_analysis.py --export
```

### 💼 Portfolio Intelligence (`manage_positions.py`)
```bash
python manage_positions.py --export
python manage_positions.py --entry-dates entry_dates.json
```

---

## 📂 Project Structure

```mermaid
graph LR
    subgraph "🎯 CLI Tools"
        R1["run_extended_scan.py"]
        R2["run_factor_ranking.py"]
        R3["run_advanced_backtest.py"]
        R4["run_vcp_backtest.py"]
        R5["run_sector_analysis.py"]
        R6["manage_positions.py"]
    end

    subgraph "src/data/"
        D1["universe_fetcher.py<br/>(NSE stock lists)"]
        D2["nse_fetcher.py<br/>(NSE HTTP API)"]
        D3["market_cache.py<br/>(Pickle + JSON cache)"]
        D4["yfinance_positions.py<br/>(Local portfolio)"]
        D5["smart_fetcher.py<br/>(Failover fetcher)"]
        D6["git_storage_fetcher.py<br/>(Cached fundamentals)"]
    end

    subgraph "src/screening/"
        S1["phase_indicators.py<br/>(Phase 1-4, VCP, Breakout)"]
        S2["indicators.py<br/>(20+ technical indicators)"]
        S3["extended_signals.py<br/>(Composite signal scorer)"]
        S4["piped_scanners.py<br/>(4 composite setups)"]
        S5["signal_engine.py<br/>(Buy/Sell decision)"]
        S6["quant_engine.py<br/>(Full pipeline orchestrator)"]
        S7["benchmark.py<br/>(Nifty 50 breadth)"]
    end

    subgraph "src/analysis/"
        A1["factor_indices.py<br/>(8 NSE factor strategies)"]
        A2["advanced_backtester.py<br/>(Portfolio backtest)"]
        A3["backtest_engine.py<br/>(Forward returns calc)"]
        A4["sector_rotation.py<br/>(15 sectors tracked)"]
        A5["position_manager.py<br/>(Stop/profit recs)"]
    end

    subgraph "src/notifications/"
        N1["telegram_notifier.py"]
        N2["telegram_bot.py"]
    end

    R1 --> D1 & D3 & S3 & S4
    R2 --> D1 & A1
    R3 --> D1 & A2
    R4 --> D1 & S5 & A3
    R5 --> A4
    R6 --> D4 & A5
    S3 --> S2
    S4 --> S3
    S5 --> S1
    S6 --> S5 & S1 & S7
    A2 --> S1
    A5 --> S1
```

---

## 📈 Backtesting Engine Architecture

```mermaid
flowchart TD
    Start["Start Backtest"] --> Fetch["Fetch 1-Year Data<br/>for N Stocks + Nifty 50"]
    Fetch --> Loop["Loop Through Each Trading Day<br/>(from day 200 onwards)"]

    Loop --> CheckPos["Check Open Positions"]
    CheckPos --> Trail{"Peak Gain > 10%<br/>& fell back to<br/>breakeven?"}
    Trail -->|Yes| SellBE["SELL at Breakeven"]
    Trail -->|No| StopLoss{"Current Loss > 8%?"}
    StopLoss -->|Yes| SellSL["SELL at Stop Loss"]
    StopLoss -->|No| Profit{"Gain ≥ 25% OR<br/>dropped 10%<br/>from Peak?"}
    Profit -->|Yes| SellTP["SELL at Profit Target"]
    Profit -->|No| Hold["HOLD Position"]

    Loop --> Regime{"Is Nifty 50<br/>in Phase 1 or 2?"}
    Regime -->|No| Skip["SKIP — Stay in Cash<br/>(Market Regime Filter)"]
    Regime -->|Yes| Scan["Scan for Phase 2<br/>+ Trend Template (7/8 criteria)"]
    Scan --> Room{"Open positions<br/>< max (10)?"}
    Room -->|Yes| Buy["BUY Signal<br/>(10% allocation per trade)"]
    Room -->|No| Hold2["Wait for Exits"]

    SellBE & SellSL & SellTP --> Record["Record Trade in History"]
    Record --> Loop
    Buy --> Loop
    Hold & Hold2 & Skip --> Loop

    Loop --> Done["End of Data"]
    Done --> Report["Generate Report:<br/>Total Return, Alpha, Win Rate,<br/>Profit Factor, Max Drawdown"]
```

---

## 🤖 Automation (GitHub Actions)

| Workflow | Schedule | Description |
|----------|----------|-------------|
| `extended_scan.yml` | Daily (6 PM IST) | Full NSE universe scan with extended signals + Telegram alerts |
| `factor_rankings.yml` | Monthly (1st) | Alpha 50, Momentum 30, Low Vol 50 rankings |
| `daily_screening_git_storage.yml` | Daily | Incremental scan with Git-cached fundamentals |

---

## ⚙️ Quick Start

### 1. Installation
```bash
git clone https://github.com/yourusername/stock-screener.git
cd stock-screener
pip install -r requirements.txt
```

### 2. Configuration (`.env`)
```env
TELEGRAM_BOT_TOKEN=your_token
TELEGRAM_CHAT_ID=your_id
```

### 3. Setup Portfolio (`data/positions.json`)
```json
[
  {"ticker": "RELIANCE.NS", "quantity": 10, "average_buy_price": 2450.0},
  {"ticker": "TCS.NS", "quantity": 5, "average_buy_price": 3400.0}
]
```

### 4. Run Your First Scan
```bash
# Quick test (10 stocks)
python run_extended_scan.py --test

# Full universe
python run_extended_scan.py

# Factor ranking
python run_factor_ranking.py --factor dual_momentum --index "NIFTY 100" --symbols 20

# Sector rotation
python run_sector_analysis.py --export

# Backtest
python run_advanced_backtest.py --days 365 --nifty
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `yfinance` | Price data and fundamentals |
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `scipy` | Statistical regression (Alpha/Beta) |
| `requests` | NSE API + Telegram |



---

## 🆕 Recent Implemented Enhancements (December 2026)

This section documents code that is present in the repository. It distinguishes implemented functionality from research ideas that have not yet been adopted.

### 1. High-Conviction Signal Selection

**Files:** `src/screening/conviction.py`, `run_extended_scan.py`, `backtest_extended_signals.py`

The daily extended scanner and extended-signal historical backtester now use a shared high-conviction selector. It filters the larger signal universe to a maximum of **10 ranked candidates**.

A candidate must satisfy all of the following:

| Filter | Implemented threshold |
|---|---:|
| Combined directional bias | Bullish or bearish |
| Bias status | Aligned |
| Directional votes | At least 3 |
| Directional consensus | At least 75% |
| Forecast strength | At least 65/100 |
| Directional score | Must agree with the combined bias |
| Maximum selected candidates | 10 |

The ranking score is a transparent heuristic, **not a probability of success**:

| Component | Weight |
|---|---:|
| Forecast strength | 35% |
| Directional consensus | 25% |
| Kalman directional score | 15% |
| Volume-pressure score | 15% |
| Liquidity score | 10% |

The selector records the conviction score, directional consensus, vote count and a human-readable eligibility reason. The live report/Telegram signal list is restricted to the selected high-conviction candidates; the underlying scan report retains broader scan diagnostics. The backtester applies the same selector so that historical candidate selection is consistent with the live screening rules.

### 2. Liquidity, Volume Pressure and Kalman Trend Features

**File:** `src/screening/market_quality.py`

The market-quality module adds features calculated from the OHLCV history available at the evaluation date:

- 20-session average traded value and 60-session median traded value.
- 20-session relative volume.
- Up-volume / down-volume ratio.
- Amihud-style illiquidity measure.
- Two-state local-linear-trend Kalman filter on log prices.
- Kalman trend slope in basis points per day and latest innovation z-score.
- Direction-aligned volume-pressure, Kalman and liquidity scores.
- Market-quality eligibility flag.

**Liquidity eligibility floor:** average traded value of ₹2 crore per day over the latest 20 observations. The feature function requires sufficient recent observations before calculating the complete feature set. These measures are screening features, not guarantees of execution liquidity or market impact.

The extended scanner attaches these features to analysed stocks. The extended-signal backtester calculates them using the historical slice ending on the signal date, avoiding use of later bars for these features.

### 3. NSE FII/FPI and DII Market-Wide Flow Context

**File:** `src/data/institutional_flows.py`

The scanner now attempts to retrieve daily cash-market FII/FPI and DII activity from the NSE endpoint and maintain a local history at:

`data/market_context/fii_dii_history.csv`

The context includes the latest available date, category-level buy/sell/net values, and rolling five-session net flow totals when the source data can be parsed. The daily workflow attempts to persist changes to this CSV in the repository.

**Important interpretation:** these are market-wide cash-market flows. They are not stock-specific institutional ownership changes, delivery data, or proof that an institution bought a particular scanned stock. If the NSE endpoint is unavailable or returns an unexpected payload, the module reports the context as unavailable rather than treating missing data as zero.

### 4. Quarterly Fundamental Quant Screen

**Files:** `src/screening/fundamental_quant.py`, `run_quarterly_fundamentals.py`, `docs/FUNDAMENTAL_QUANT_RESEARCH.md`

A separate cross-sectional fundamental ranking workflow has been added. It defaults to the **NIFTY 500** universe and can also be run manually for another supported index.

#### Fundamental dimensions

| Dimension | Inputs currently used |
|---|---|
| Profitability (25%) | Gross profit / assets, gross margin, operating margin, CFO / net income, accrual quality |
| Growth (25%) | Quarterly revenue YoY and EPS YoY |
| Financial safety (20%) | Debt/equity, current ratio, asset growth and share-count change |
| Value (15%) | P/E, P/B, EV/EBITDA and dividend yield |
| Fundamental strength (15%) | Piotroski-inspired nine-signal F-score |

Each input is converted to a cross-sectional percentile rank. Where a sector has at least five valid observations, sector-relative ranks are used; smaller groups fall back to the overall universe rank. Negative valuation multiples are excluded from the positive-multiple value ranking.

Missing metrics remain missing and are excluded from the relevant row's score denominator. A stock must have at least **55% weighted component coverage** to remain in the ranked output. The composite weights above are the current implemented research heuristics; they are **not claimed to be optimal or prescribed by the cited papers**.

The nine-signal F-score is Piotroski-inspired and uses available annual statement data for profitability, cash flow, accrual/cash-flow quality, leverage, liquidity, gross profitability, asset turnover and share dilution. Missing signals are excluded from its available-signal denominator. It is not represented as an exact reproduction of the original paper's data definitions.

For banks and insurers, the current implementation avoids applying industrial debt-to-equity and current-ratio measures. It does not yet implement a complete bank- or insurer-specific fundamental scorecard.

#### Data, outputs and automation

- Data provider: Yahoo Finance through `yfinance`, using annual and quarterly statements plus company metadata.
- Default universe: NIFTY 500.
- Parallel statement retrieval with configurable worker count.
- Output files: timestamped PDF, CSV and JSON under `data/reports/fundamentals/`.
- PDF: methodology, ranked top 30 and research/data limitations.
- Telegram: top-10 text summary and PDF document, when credentials are configured and the Telegram API accepts the requests.
- GitHub Actions workflow: `.github/workflows/quarterly_fundamentals.yml`.
- Scheduled run: 15 February, May, August and November at 12:00 UTC (17:30 IST); manual dispatch supports an index input.
- Workflow artifacts: PDF, CSV and JSON, retained for 90 days.

**Data limitation:** Yahoo Finance statements and current company metadata are not a guaranteed point-in-time historical filings database. This screen is a quarterly research ranking, not a survivorship-bias-free historical portfolio backtest. Statement coverage and line-item definitions can vary across issuers. Archive snapshots and validate reported filings before relying on the rankings.

### 5. Extended-Scan Telegram and Report Delivery

**Files:** `run_extended_scan.py`, `src/notifications/telegram_notifier.py`, `.github/workflows/extended_scan.yml`

The extended scan generates a PDF report and passes the report path to the Telegram notifier. When a PDF exists, the notifier sends the document with a generated-time caption rather than replacing the report with a short text-only list. The notifier also has a text fallback if a PDF is unavailable and supports standalone document delivery for the quarterly fundamental report.

Telegram credentials are read from `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`; credentials should be stored as GitHub Actions secrets and must not be committed to the repository.

The daily workflow attempts to persist the NSE FII/DII history CSV and uploads scan report artifacts (TXT, JSON and PDF) with 14-day retention. A workflow configuration or code path does not itself prove that a scheduled scan completed or that Telegram delivery succeeded; confirm the corresponding Actions run and delivery logs.

### 6. Tests Added for the New Functionality

New test modules include:

- `tests/test_conviction_selection.py` — eligibility gates, consensus and top-pick selection.
- `tests/test_market_quality.py` — liquidity, volume and Kalman feature calculations.
- `tests/test_fundamental_quant.py` — fundamental extraction/scoring behaviour and missing-data coverage.

The repository's Trading Logic Tests workflow runs the unit-test suite. A successful test run validates the tested code paths; it does not establish live-market profitability, successful NSE data retrieval on every run, or confirmed Telegram delivery.

### 7. What Has Not Been Changed or Claimed

- The Minervini SEPA® Trend Template and VCP methodology have not been redesigned as part of these additions.
- The institutional and academic papers in the research section below are references for future evaluation; their proprietary methods have not been copied into the live strategy.
- The current composite weights are heuristic configuration, not paper-derived optimal weights.
- No claim is made that the fundamental screen has a validated historical return, Sharpe ratio or drawdown.
- The market-wide FII/DII data is not interpreted as stock-level institutional activity.
- No trade execution is performed by the project.

---

## 📚 Quantitative Research Reading List & Future Research

This section records institutional and academic research identified for future evaluation. **The papers below are references, not a statement that their methods, factor weights, or portfolio constructions have been implemented in this repository.** Existing strategies and the Minervini SEPA® methodology are unchanged by this documentation.

### Institutional quantitative research

| Institution | Research | Relevance to future research |
|---|---|---|
| AQR | [Portfolio Construction Matters: A Simple Example Using Value and Momentum Themes](https://www.aqr.com/Insights/Research/Journal-Article/Portfolio-Construction-Matters-A-Simple-Example-Using-Value-and-Momentum-Themes) | Compare combining factor scores at stock level with combining separately constructed factor portfolios. |
| AQR | [Factor Momentum Everywhere](https://www.aqr.com/Insights/Research/Journal-Article/Factor-Momentum-Everywhere) | Study persistence in factor returns and dynamic factor allocation. |
| AQR | [Value and Momentum Everywhere](https://www.aqr.com/Insights/Research/Journal-Article/Value-and-Momentum-Everywhere) | Examine diversification between value and momentum. |
| AQR | [How Do Factor Premia Vary Over Time?](https://www.aqr.com/Insights/Research/Journal-Article/How-Do-Factor-Premia-Vary-Over-Time) | Evaluate factor-premium stability and time variation. |
| AQR | [Momentum-Managed Equity Factors](https://www.aqr.com/Insights/Research/Journal-Article/Momentum-Managed-Equity-Factors) | Investigate factor timing as a separate overlay. |
| Research Affiliates | [Finding Smart Beta in the Factor Zoo](https://www.researchaffiliates.com/publications/articles) | Establish a disciplined standard for selecting and validating factors. |
| Research Affiliates | [Fundamental Indexing research](https://www.researchaffiliates.com/strategies/fundamental-index) | Examine fundamental weighting using company financial characteristics. |
| MSCI | [How Can Factors Be Combined?](https://www.msci.com/research-and-insights) | Compare bottom-up and top-down multi-factor construction. |
| MSCI | [Foundations of Factor Investing](https://www.msci.com/research-and-insights) | Reference for factor definitions and implementation. |
| MSCI | [Quality Time: Understanding Factor Investing](https://www.msci.com/research-and-insights) | Study quality descriptors including profitability, leverage and earnings variability. |
| MSCI | [Efficient Multi-Factor Indexing](https://www.msci.com/research-and-insights) | Examine risk-constrained multi-factor portfolio construction. |
| Man Group / Man AHL | [Man Institute research](https://www.man.com/maninstitute) | Research trend horizons, systematic signals and portfolio construction. |
| Two Sigma | [Research](https://www.twosigma.com/articles/) | Explore machine learning, macroeconomic context and systematic portfolio research. |
| S&P Dow Jones Indices | [Factor research](https://www.spglobal.com/spdji/en/research-insights/) | Review factor-index construction and evidence relevant to Indian equities. |

### Foundational academic research

| Research | Topic | Potential application |
|---|---|---|
| Piotroski (2000), [Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers](https://www.ivey.uwo.ca/media/3775523/value_investing_the_use_of_historical_financial_statement_information.pdf) | Financial-statement strength / F-score | Fundamental quality and financial-strength signals. |
| Sloan (1996), [Do Stock Prices Fully Reflect Information in Accruals and Cash Flows About Future Earnings?](https://www.cuhk.edu.hk/acy2/workshop/June2009Wasley/1996TAR%29.pdf) | Accruals and earnings quality | Cash-flow versus accounting-earnings quality. |
| Novy-Marx (2013), [The Other Side of Value: The Gross Profitability Premium](https://www.nber.org/papers/w15940) | Gross profitability | Profitability factor definition. |
| Fama & French (2015), [A Five-Factor Asset Pricing Model](https://doi.org/10.1016/j.jfineco.2014.10.010) | Market, size, value, profitability and investment | Factor-model benchmark. |
| Daniel & Moskowitz (2016), [Momentum Crashes](https://www.nber.org/papers/w20439) | Momentum risk and crash behaviour | Momentum drawdown and regime-risk analysis. |
| DeMiguel, Garlappi & Uppal (2009), [Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?](https://doi.org/10.1093/rfs/hhm075) | Portfolio weighting and estimation error | Equal-weighted benchmark against optimised allocations. |
| Bailey & López de Prado (2014), [The Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) | Multiple testing and selection bias | More conservative evaluation of backtested strategies. |
| Bailey et al. (2015), [The Probability of Backtest Overfitting](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253) | Backtest overfitting | Robustness checks when comparing many strategies. |

### Research principles before changing strategy weights

1. Treat published factor definitions and portfolio constructions as hypotheses to reproduce and test, not as automatically optimal settings for NSE stocks.
2. Compare equal-weighted factor combinations, paper-defined constructions and empirically estimated weights.
3. Separate stock-level factor scoring, factor combination and portfolio-level risk optimisation.
4. Compare monthly, quarterly and semi-annual rebalancing with realistic turnover and transaction-cost assumptions.
5. Use point-in-time financial statements and historical universe constituents wherever possible; current or revised financial data can introduce look-ahead and survivorship bias.
6. Use walk-forward or other robust out-of-sample evaluation, and account for multiple testing and backtest overfitting.
7. Report results by market regime, sector and liquidity bucket, not only aggregate returns.

**Implementation status:** This is a research roadmap only. No factor weights, strategy frequencies, signal logic or Minervini methodology are changed by adding this README section. Research findings must be independently reproduced on the Indian-equity universe before being adopted.

---

## 🛡️ Disclaimer

Alpha Capital Intelligence is an analysis tool only. It does **NOT** execute trades. Do not trade solely based on these signals. Systematic trading involves risk. Always consult with a qualified financial advisor and perform your own due diligence.
