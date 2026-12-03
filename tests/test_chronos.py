import unittest
import numpy as np
import pandas as pd
from backtest import panel, samples
from chronos_model import quarterly_rates, build_inputs, predict_rows, timestamp


class FakePipeline:
    """Stands in for Chronos-2: predicts the last observed context value and records what it saw."""
    def __init__(self):
        self.calls = []

    def predict_df(self, df, future_df, id_column, timestamp_column, target, prediction_length, quantile_levels,
                   **kwargs):
        self.calls.append((df, future_df))
        last = df.dropna(subset=[target]).groupby(id_column)[target].last()
        out = future_df[[id_column, timestamp_column]].copy()
        out['0.5'] = out[id_column].map(last)
        return out


class ChronosBridgeTest(unittest.TestCase):
    def setUp(self):
        q = pd.period_range('2010Q1', '2022Q4', freq='Q')
        self.banks = pd.DataFrame(dict(bank=1, quarter=q, loans=100., nco_ytd=q.quarter * 2.))
        self.macro = pd.DataFrame(dict(unemployment=np.arange(len(q), dtype=float), gdp_growth=1.), index=q)

    def test_quarterly_rate_uses_previous_loans_and_keeps_gaps(self):
        banks = self.banks[self.banks.quarter != '2012Q2']
        rates = quarterly_rates(banks).set_index('quarter').rate_bp
        self.assertAlmostEqual(rates[pd.Period('2011Q3')], 200.)  # flow 2 over loans 100
        self.assertTrue(np.isnan(rates[pd.Period('2010Q1')]))       # no previous loans
        self.assertTrue(np.isnan(rates[pd.Period('2012Q2')]))       # missing quarter
        self.assertTrue(np.isnan(rates[pd.Period('2012Q3')]))       # needs Q2 year-to-date value

    def test_context_stops_at_origin_and_future_carries_path(self):
        frame = panel(self.banks, self.macro)
        rows = frame[frame.quarter == '2015Q2']
        context, future = build_inputs(rows, quarterly_rates(self.banks), self.macro)
        self.assertEqual(context.timestamp.max(), timestamp([pd.Period('2015Q2')])[0])
        self.assertEqual(list(future.timestamp), list(timestamp(pd.period_range('2015Q3', '2016Q2', freq='Q'))))
        self.assertEqual(list(future.unemployment), [22., 23., 24., 25.])

    def test_four_quarter_sum_matches_target_units(self):
        frame = panel(self.banks, self.macro)
        _, cal, _ = samples(frame)
        fake = FakePipeline()
        pred = predict_rows(fake, cal, quarterly_rates(self.banks), self.macro, 256)
        # Last observed rate is 200 bp a quarter, so the 4-quarter sum is 800 bp = 0.08 of origin loans.
        self.assertTrue(np.allclose(pred.prediction, .08))
        self.assertEqual(len(fake.calls), cal.quarter.nunique())


if __name__ == '__main__':
    unittest.main()
