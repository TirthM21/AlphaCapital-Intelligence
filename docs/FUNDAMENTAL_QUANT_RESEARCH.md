# Quarterly Fundamental Quant Strategy — Research Notes

This strategy is separate from the Minervini/SEPA and VCP implementations. It does not modify those rules.

## Research base

1. Piotroski (2000), *Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers*, Journal of Accounting Research. A nine-signal accounting score covering profitability, leverage/liquidity and operating efficiency.
2. Walkshäusl (2020), *Piotroski's FSCORE: international evidence*, Journal of Asset Management. Finds the score remains return-predictive across developed non-US and emerging markets in 2000–2018.
3. Novy-Marx (2013), *The other side of value: The gross profitability premium*, Journal of Financial Economics. Gross profitability/assets has cross-sectional explanatory power comparable to book-to-market; profitability improves value strategies.
4. Asness, Frazzini & Pedersen (2019), *Quality Minus Junk*, Review of Accounting Studies. Defines quality across profitability, growth and safety and documents a quality premium across 24 countries.
5. Fama & French (2015), *A five-factor asset pricing model*, Journal of Financial Economics. Adds profitability and investment factors to size, value and market.
6. Agrawal, Sehgal & Vasishth (2020), *Firm Attributes, Corporate Fundamentals and Investment Strategies: An Empirical Study for Indian Stock Market*, Management and Labour Studies. NSE 200-company sample; bivariate strategies and fundamental filters matter.
7. Lalwani & Chakraborty (2018), *Quality investing in the Indian stock market*, Managerial Finance. BSE-500 evidence supports gross profitability and Grantham quality measures.
8. Sehgal & Pandey (2021), *Firm quality and stock returns: Evidence from India*, Investment Analysts Journal. Indian evidence highlights profitability and safety; short-horizon quality effects interact with momentum.
9. Jacob, Pradeep & Varma (2022), *Performance of quality factor in Indian Equity Market*, IIMA Working Paper. Reports quality-factor performance in India, with profitability and payout important dimensions.
10. Rastogi (2025), *Fundamental Analysis: Evidence from India*, ISB dissertation. Prowess-based Indian Piotroski-style analysis over 2013–2022; useful as recent local evidence, but a dissertation rather than a peer-reviewed journal article.
11. Sen (2009), *Earnings surprise and sophisticated investor preferences in India*, Journal of Contemporary Accounting & Economics. Reports post-earnings-announcement drift in an Indian BSE sample.
12. Sloan (1996), *Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings?*, The Accounting Review. Motivates cash-flow versus accounting-earnings quality.
13. Fama & French (2006), *Profitability, investment and average returns*, Journal of Financial Economics. Connects profitability and investment to expected returns.
14. Novy-Marx (2013) plus Piotroski (2000) motivate combining quality with valuation rather than ranking cheapness alone.

## Implemented composite

- Profitability: gross margin, operating margin, operating cash flow / net income.
- Growth: quarterly revenue YoY and EPS YoY.
- Safety: leverage, current ratio, asset growth and share-count change (industrial metrics excluded for financial firms).
- Value: positive P/E, P/B and EV/EBITDA inverses plus dividend yield.
- Fundamental strength: Piotroski-style score where data is available.

Weights: profitability 25%, growth 25%, safety 20%, value 15%, fundamental strength 15%. Each component is percentile-ranked across the scanned universe. Missing values are not converted to zero; per-stock score is renormalized over available factors and at least 55% weighted coverage is required.

## Data and validation limitations

- Yahoo Finance is a convenience data source, not a guaranteed complete or point-in-time Indian filings database. Statement labels and coverage vary by issuer.
- Current metadata and latest statements are not a historical point-in-time dataset. This scan is a quarterly cross-sectional research screen, not a survivorship-bias-free backtest.
- F-score is Piotroski-inspired, not claimed to be a byte-for-byte reproduction: exact inputs and signal availability differ across Yahoo statement coverage.
- Financial firms require sector-specific balance-sheet logic; this first version avoids applying industrial debt/current-ratio tests to banks/insurers but does not yet have a fully bank-specific scorecard.
- Do not infer stock-level FII/DII transactions from market-wide daily FII/DII totals.
- Quarterly snapshots should be archived and followed by forward-return tracking before any live capital allocation.

15. Cooper, Gulen & Schill (2008), *Asset Growth and the Cross-Section of Stock Returns*, Journal of Finance. Asset growth is a strong predictor of subsequent abnormal returns.
16. Watanabe, Xu, Yao & Yu (2013), *The Asset Growth Effect: Insights from International Equity Markets*, Journal of Financial Economics. Reports a negative relation between asset growth and subsequent returns internationally.
17. Dayanandan & Sra (2018), *Accrual Management and Expected Stock Returns in India*, Journal of Accounting in Emerging Economies. Uses 1,135 Indian non-financial firms and examines discretionary accruals.
18. Chopra & Miglani (2018), *Do Stock Markets Acceptably Reflect Earnings Manipulation? Analysis of Indian Manufacturing Firms*, DECISION. Examines earnings quality, accruals and Beneish M-score in Indian manufacturing.
19. Kumari & Mishra (2020), *Value Relevance of Aggregated and Disaggregated Earnings in India*. Examines earnings, accruals and cash-flow components in Indian firms.
20. Sen (2009), *Earnings Surprise and Sophisticated Investor Preferences in India*, Journal of Contemporary Accounting & Economics. Reports post-earnings-announcement drift in an Indian BSE sample.
21. Dawar (2014), *Earnings Persistence and Stock Prices: Empirical Evidence from an Emerging Market*, Journal of Financial Reporting and Accounting. Studies persistence and valuation relevance of earnings, book value, accruals and cash flows in India.
22. Tripathi & Singh (2021), *Fama-French Five-Factor Asset Pricing Model: Empirical Evidence from Indian Stock Market*. Tests size, value, profitability and investment factors in an Indian sample.
23. Jacob, Pradeep & Varma (2022), *Performance of Quality Factor in Indian Equity Market*, IIMA Working Paper. Reports quality factor performance in India and highlights profitability and payout.
24. Narayan & Bannigidadmath (2015), *Are Indian Stock Returns Predictable?*, Journal of Banking & Finance. Reports out-of-sample predictability in Indian industry and characteristic-sorted portfolios.
25. Bannigidadmath & Narayan (2016), *Stock Return Predictability and Determinants of Predictability and Profits*, Emerging Markets Review. Examines financial ratios and Indian sectoral predictability.
26. Srinivasan & Narasimhan, *An Evaluation of Value Relevance of Consolidated Earnings and Cash Flow Reporting in India*, IIM Bangalore Working Paper. Finds differences in value relevance between consolidated and parent-only reporting.
27. Ng & Shen (2019), *Quality Investing in Asian Stock Markets*, Accounting & Finance. Finds gross profitability and F-score positively associated with subsequent returns in five Asian markets.
28. Novy-Marx (2013), *The Other Side of Value: The Gross Profitability Premium*, Journal of Financial Economics. Supports gross profitability as a major quality factor.
29. Asness, Frazzini & Pedersen (2019), *Quality Minus Junk*, Review of Accounting Studies. Develops a multi-dimensional quality factor across profitability, growth and safety.
30. Walkshäusl (2020), *Piotroski's FSCORE: International Evidence*, Journal of Asset Management. Reports international predictive value for accounting-based financial strength.

## Primary references / links

- Piotroski (2000): https://doi.org/10.2307/2672906
- Walkshäusl (2020): https://doi.org/10.1057/s41260-020-00157-2
- Novy-Marx (2013): https://doi.org/10.1016/j.jfineco.2013.01.003
- Asness, Frazzini & Pedersen (2019): https://doi.org/10.1007/s11142-018-9470-2
- Fama & French (2015): https://doi.org/10.1016/j.jfineco.2014.10.010
- Agrawal, Sehgal & Vasishth (2020): https://doi.org/10.1177/0258042X20927995
- Lalwani & Chakraborty (2018): https://doi.org/10.1108/MF-07-2017-0248
- Sehgal & Pandey (2021): https://doi.org/10.1080/10293523.2021.1991130
- Sen (2009): https://doi.org/10.1016/j.jcae.2008.11.001
- Sloan (1996): https://doi.org/10.2308/accr.1996.71.3.289

- Cooper, Gulen & Schill (2008): https://doi.org/10.1111/j.1540-6261.2008.01370.x
- Watanabe et al. (2013): https://doi.org/10.1016/j.jfineco.2012.12.002
- Dayanandan & Sra (2018): https://doi.org/10.1108/JAEE-08-2016-0073
- Chopra & Miglani (2018): https://doi.org/10.1007/s40622-018-0191-y
- Kumari & Mishra (2020): https://doi.org/10.1016/j.intaccaudtax.2020.100321
- Dawar (2014): https://doi.org/10.1108/JFRA-06-2013-0044
- Tripathi & Singh (2021): https://doi.org/10.1504/IJBG.2021.111959
- Narayan & Bannigidadmath (2015): https://doi.org/10.1016/j.jbankfin.2015.05.001
- Bannigidadmath & Narayan (2016): https://doi.org/10.1016/j.ememar.2015.12.003
- Ng & Shen (2019): https://doi.org/10.1111/acfi.12446
- Jacob, Pradeep & Varma (2022): https://www.iima.ac.in/sites/default/files/2022-12/Wp-2022-11-01.pdf
