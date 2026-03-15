# src/scoring/scorer.py

import pandas as pd

class ScoringModel:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def _convert_buyer_demand(self):
        rating_map = {
            'A+': 9, 'A': 8, 'A-': 7,
            'B+': 6, 'B': 5, 'B-': 4,
            'C+': 3, 'C': 2, 'C-': 1,
            'D+': 0, 'D': -1, 'D-': -2, 'E': -3
        }
        self.df['buyerDemandScore'] = self.df['buyerDemand'].map(rating_map)

    def _calculate_percentiles(self):
        def percentile(col, invert=False):
            return col.rank(pct=True, method="max").apply(lambda x: (1 - x) * 100 if invert else x * 100)

        self.df['eps_percentile'] = percentile(self.df['epsStrength'])
        self.df['price_percentile'] = percentile(self.df['priceStrength'])
        self.df['buyer_percentile'] = percentile(self.df['buyerDemandScore'])
        self.df['group_percentile'] = percentile(self.df['groupRank'], invert=True)

    def _final_score(self):
        cols = ['eps_percentile', 'price_percentile', 'buyer_percentile', 'group_percentile']
        self.df['final_score'] = self.df[cols].mean(axis=1)

    def score(self) -> pd.DataFrame:
        self._convert_buyer_demand()
        self._calculate_percentiles()
        self._final_score()
        return self.df.sort_values(by='final_score', ascending=False).reset_index(drop=True)
