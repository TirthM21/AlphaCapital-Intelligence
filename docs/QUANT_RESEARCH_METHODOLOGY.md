# Quant Research Methodology

## Scope and interpretation

The scanner is a research and idea-generation tool, not an execution system. A factor rank is a same-universe cross-sectional ranking, not an expected return or probability. The Lorentzian KNN output is a weighted neighbor vote, not a calibrated probability. A strategy's profitability is not established until the complete strategy is evaluated out of sample with realistic costs, liquidity constraints and survivorship-aware data.

## Methods now in the codebase

### Cross-sectional factor ranking
The daily factor snapshot includes 1-, 3- and 6-month price momentum, short-term reversal, a rolling log-price trend t-statistic, realized volatility, downside volatility and an Amihud-style illiquidity proxy. At report time, each feature is ranked cross-sectionally and combined using explicit fixed weights. Lower volatility, downside risk and illiquidity receive better ranks. This follows the broad empirical asset-pricing evidence that momentum, reversal, size/value and other firm characteristics can contain cross-sectional information; it does not claim the exact weights are optimal.

### Lorentzian-distance KNN
The former weighted RSI/EMA/volume formula has been replaced by a nearest-neighbor vote. The distance is the sum of log(1 + absolute standardized feature difference), a Lorentzian-style metric. Features are RSI displacement, EMA distance, 5- and 20-session momentum, and volume surprise. Training labels are the direction of the subsequent five-session close-to-close return. Only observations whose five-session outcomes have matured before the forecast observation are eligible. The inverse-distance weighted bullish vote is reported on a 0-100 scale and is not a calibrated probability.

### Triple-barrier event labels
For each observation, the profit and stop barriers are set using rolling daily log-return volatility scaled by the square root of the maximum holding horizon. The first barrier touched determines the event label; otherwise the vertical time barrier determines the outcome. If both price barriers are touched within the same OHLC bar, the implementation resolves the ambiguity conservatively in favor of the stop barrier. Event end timestamps are retained for purging.

### Purged expanding-window validation
The optional research backtest pools causal factor rows across securities, fits an elastic-net logistic classifier to triple-barrier outcomes, and evaluates strictly chronological expanding folds. Training events whose label-resolution windows overlap the test period are removed. It reports out-of-sample Brier score, Brier skill versus the base-rate forecast, log loss, ROC AUC, expected calibration error, precision, recall, net trade returns, signal-date cohort returns and daily cross-sectional Spearman rank IC/ICIR when cohort size permits. A configurable round-trip cost haircut is applied. It deliberately does not report annualized Sharpe or portfolio drawdown from overlapping event returns; those require a position-level portfolio simulator.

Run:
```bash
python run_quant_research_backtest.py --index "NIFTY 500" --cost-bps 30
python run_quant_research_backtest.py --full --cost-bps 30
```

The 30 bp default is an explicit sensitivity assumption, not a claim about every NSE stock. Change it to reflect brokerage, STT, exchange charges, GST, stamp duty, slippage, impact and liquidity for the securities and order sizes being studied.

## India-specific evidence and implications

- Chui, Ranganathan, Rohit and Veeraraghavan (2023), *Momentum, reversals and liquidity: Indian evidence*, Pacific-Basin Finance Journal 82, 102193. Their BSE sample finds intermediate/long-horizon momentum, stronger momentum among more liquid stocks, and short/intermediate reversals concentrated in illiquid stocks. This is directly relevant to testing liquidity-conditioned momentum and separate liquid/illiquid universes; it does not validate the current model's weights. https://doi.org/10.1016/j.pacfin.2023.102193
- Mohapatra and Misra (2020), *Momentum returns: A portfolio-based empirical study to establish evidence, factors and profitability in Indian stock market*, IIMB Management Review 32(1), 75-84. https://doi.org/10.1016/j.iimb.2019.07.007
- Sehgal and Pandey (2021), *Firm quality and stock returns: Evidence from India*, Investment Analysts Journal 50(3), 189-208. The paper highlights profitability and safety dimensions of quality. Adding these requires point-in-time financial statements, not current snapshot fundamentals. https://doi.org/10.1080/10293523.2021.1991130

## Research references

1. Cakici, Fieberg, Metko and Zaremba (2023), *Machine learning goes global: Cross-sectional return predictability in international stock markets*, Journal of Economic Dynamics and Control 155, 104725. https://doi.org/10.1016/j.jedc.2023.104725
2. Fieberg et al. (2023), *Machine learning techniques for cross-sectional equity returns' prediction*, OR Spectrum 45, 289-323. https://doi.org/10.1007/s00291-022-00693-w
3. Zeng, Marshall, Nguyen and Visaltanachoti (2023), *Technical indicators and cross-sectional expected returns*, Global Finance Journal 56, 100781. https://doi.org/10.1016/j.gfj.2022.100781
4. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley. Triple-barrier labelling, purging, embargo and combinatorial purged cross-validation.
5. Bailey, Borwein, López de Prado and Zhu (2015), *The Probability of Backtest Overfitting*, Journal of Computational Finance. https://ssrn.com/abstract=2326253
6. Bailey and López de Prado (2014), *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality*, Journal of Portfolio Management 40(5), 94-107. https://doi.org/10.3905/jpm.2014.40.5.094
7. Salhi et al. (2016), *Regime switching model for financial data: Empirical risk analysis*, Physica A 461, 148-157. https://doi.org/10.1016/j.physa.2016.05.002
8. Chui, Ranganathan, Rohit and Veeraraghavan (2023), *Momentum, reversals and liquidity: Indian evidence*, Pacific-Basin Finance Journal 82, 102193. https://doi.org/10.1016/j.pacfin.2023.102193. This is particularly relevant to NSE screening because it documents the interaction between momentum, reversal and liquidity in Indian equities.

## Selection-bias diagnostics

`probability_of_backtest_overfitting(returns_matrix, n_blocks=8)` implements CSCV on a complete observations-by-strategies return matrix. It estimates the fraction of symmetric splits in which the in-sample winner ranks below the out-of-sample median. `deflated_sharpe_ratio(returns, n_trials)` applies an expected-maximum-Sharpe hurdle that increases with the number of tried strategies and accounts for skewness and kurtosis. Both require the complete record of candidate trials; do not pass only the winning strategy and interpret the result as a full search correction. CSCV/PBO complements, but does not replace, chronological walk-forward and a final untouched holdout.

## Limitations and next validation gates

- The scanner's daily factor score is a transparent heuristic composite; weights have not been optimized or validated as profitable.
- The five-session KNN score is a directional neighbor vote; calibration has not been fitted.
- The pooled logistic research backtest is an initial benchmark model, not a final trading strategy. Barrier fills assume execution exactly at the barrier and do not yet model overnight gaps or intraday path uncertainty beyond the conservative same-bar tie rule. It does not yet include point-in-time fundamentals, delisted securities, corporate-action audit, exchange-specific execution simulation, market impact, borrow constraints, position-level portfolio constraints, a probability-of-backtest-overfitting estimate, or a deflated Sharpe ratio.
- The research runner should be evaluated across multiple market regimes and universes, with sensitivity analysis for horizons, barrier widths, transaction costs and model hyperparameters. Do not promote a model based on one holdout or a single Sharpe ratio.
- Historical yfinance data and the current universe may have survivorship and revision biases. Results are conditional on the data source and universe actually supplied.
- No model is deployed to place orders.


## Additional literature added to the research reading list

- Gu, Kelly and Xiu (2020), *Empirical Asset Pricing via Machine Learning*, Review of Financial Studies. https://doi.org/10.1093/rfs/hhaa009
- Fama and French (2015), *A five-factor asset pricing model*, Journal of Financial Economics. https://doi.org/10.1016/j.jfineco.2014.10.010
- Kelly, Pruitt and Su (2019), *Characteristics are covariances: A unified model of risk and return*, Journal of Financial Economics. https://doi.org/10.1016/j.jfineco.2019.05.001
- Kozak, Nagel and Santosh (2020), *Shrinking the cross-section*, Journal of Financial Economics. https://doi.org/10.1016/j.jfineco.2019.06.008
- Harvey, Liu and Zhu (2016), *... and the Cross-Section of Expected Returns*, Review of Financial Studies. https://doi.org/10.1093/rfs/hhv059
- Arian, Mobarekeh and Seco (2024), *Backtest overfitting in the machine learning era*, Knowledge-Based Systems. https://doi.org/10.1016/j.knosys.2024.112477
- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*, Journal of Financial Econometrics. https://doi.org/10.1093/jjfinec/nbp001
- Kato (2024), *Conformal Predictive Portfolio Selection*, arXiv. https://arxiv.org/abs/2410.16333
- Capponi et al. (2025), *The nonstationarity-complexity tradeoff in return prediction*, arXiv. https://arxiv.org/abs/2512.23596
