import unittest
import numpy as np
import pandas as pd
import intervals


def frames(n_banks=50, seed=0):
    rng = np.random.default_rng(seed)
    cal_q = pd.period_range('2015Q4', '2018Q4', freq='Q')
    test_q = pd.period_range('2019Q4', '2023Q4', freq='Q')
    def make(quarters, shock):
        rows = []
        for q in quarters:
            err = rng.normal(0, .001, n_banks) * (shock if q in (pd.Period('2019Q4'), pd.Period('2020Q1')) else 1)
            rows.append(pd.DataFrame(dict(bank=np.arange(n_banks), quarter=q, loans=100., actual=err,
                                          prediction=0., model='m', log_loans=rng.normal(10, 1, n_banks),
                                          rate_volatility=.001)))
        return pd.concat(rows, ignore_index=True)
    return make(cal_q, 1), make(test_q, 6)


class IntervalTest(unittest.TestCase):
    def test_adaptive_waits_for_matured_outcomes(self):
        cal, test = frames()
        r = intervals.adaptive(cal, test)
        by_origin = pd.Series(r, index=test.sort_values(['quarter', 'bank']).quarter.to_numpy()).groupby(level=0).first()
        first = by_origin.index[0]
        # Before any holdout outcome matures, the radius equals the static split radius.
        static = intervals.split(cal, test)[0]
        for h in range(4):
            self.assertAlmostEqual(by_origin[first + h], static)
        # After the shocked origins mature, intervals widen.
        self.assertGreater(by_origin[first + 4], static)

    def test_variants_cover_all_rows(self):
        cal, test = frames()
        table = intervals.intervals(test, cal)
        self.assertEqual(len(table), 4 * len(test))
        self.assertFalse(table[['lower', 'upper']].isna().any().any())
        summary = intervals.metrics(table)
        overall = summary[summary.origin == 'all']
        self.assertTrue((overall.coverage_band_low <= overall.coverage_band_high).all())


if __name__ == '__main__':
    unittest.main()
