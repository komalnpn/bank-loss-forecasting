import unittest
import numpy as np
import pandas as pd
from backtest import panel, samples


class TargetTest(unittest.TestCase):
    def setUp(self):
        q = pd.period_range('2010Q1','2022Q4',freq='Q')
        self.banks = pd.DataFrame(dict(bank=1, quarter=q, loans=100., nco_ytd=q.quarter*2.))
        self.macro = pd.DataFrame(dict(unemployment=np.arange(len(q)),gdp_growth=1.),index=q)

    def test_target_and_calendar(self):
        data = panel(self.banks,self.macro)
        row = data[data.quarter == '2011Q3'].iloc[0]
        self.assertAlmostEqual(row.actual,.08)
        self.assertAlmostEqual(row.trailing_rate,.08)
        self.assertEqual(row.unemployment_1,7)
        self.assertEqual(row.unemployment_4,10)
        self.assertTrue(data.actual.tail(4).isna().all())

    def test_gap_invalidates_horizon(self):
        banks = self.banks[self.banks.quarter != '2012Q1']
        result = panel(banks,self.macro).set_index('quarter')
        self.assertTrue(pd.isna(result.loc['2011Q3','actual']))

    def test_purged_splits(self):
        train,cal,test = samples(panel(self.banks,self.macro))
        self.assertLessEqual(train.quarter.max()+4,cal.quarter.min())
        self.assertLessEqual(cal.quarter.max()+4,test.quarter.min())
        self.assertEqual(test.quarter.min()+1,pd.Period('2020Q1'))
