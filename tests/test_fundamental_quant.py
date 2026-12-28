import pandas as pd

from src.screening.fundamental_quant import score_fundamental_universe


def test_fundamental_scores_rank_complete_strong_firm_higher():
    rows = [
        {"ticker": "STRONG", "sector": "Industrials", "gross_margin": 45, "operating_margin": 22,
         "cfo_to_net_income": 1.4, "quarterly_revenue_yoy": 25, "quarterly_eps_yoy": 30,
         "debt_to_equity": 20, "current_ratio": 2.2, "asset_growth": 4, "shares_change": -1,
         "pe": 22, "pb": 3, "ev_ebitda": 14, "dividend_yield": .02, "f_score": 8},
        {"ticker": "WEAK", "sector": "Industrials", "gross_margin": 12, "operating_margin": 3,
         "cfo_to_net_income": .4, "quarterly_revenue_yoy": -5, "quarterly_eps_yoy": -12,
         "debt_to_equity": 180, "current_ratio": .7, "asset_growth": 25, "shares_change": 5,
         "pe": 60, "pb": 8, "ev_ebitda": 35, "dividend_yield": 0, "f_score": 2},
    ]
    ranked = score_fundamental_universe(rows)
    assert ranked.iloc[0]["ticker"] == "STRONG"
    assert ranked.iloc[0]["fundamental_score"] > ranked.iloc[1]["fundamental_score"]


def test_missing_data_not_treated_as_zero_or_full_coverage():
    ranked = score_fundamental_universe([
        {"ticker": "SPARSE", "gross_margin": 30, "quarterly_revenue_yoy": 10}
    ])
    assert ranked.empty
