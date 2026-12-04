"""Deposit-weighted flood exposure per bank-quarter and a with/without comparison for boosting.

Specified before scoring: a county is flood-hit in a quarter if FEMA declared a disaster there that quarter
with incidentType in FLOOD_TYPES (by declarationDate). Bank weights are branch deposit shares from the latest
Summary of Deposits survey published by the quarter end (the June 30 survey is used from Q4 of the same year).
flood_past = deposit share hit in quarters t-3..t (known at the origin).
flood_future = deposit share hit in quarters t+1..t+4 (the realized path, like the realized macro path).
Boosting is refit with the same hyperparameters and the same fit/holdout rows; only the feature set changes.

Usage: python flood_feature.py data/empirical-through-2026Q3 results/flood-through-2026Q3
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from backtest import FEATURES, panel, samples, score

ROOT = Path(__file__).resolve().parent
FLOOD_TYPES = {'Flood', 'Hurricane', 'Severe Storm', 'Severe Storm(s)', 'Coastal Storm', 'Tropical Storm', 'Typhoon'}


def county_hits():
    d = pd.read_csv(ROOT / 'data/fema/declarations.csv', dtype={'fipsStateCode': str, 'fipsCountyCode': str})
    d = d[d.incidentType.isin(FLOOD_TYPES) & (d.fipsCountyCode != '000')]
    d['county'] = d.fipsStateCode.str.zfill(2) + d.fipsCountyCode.str.zfill(3)
    d['quarter'] = pd.PeriodIndex(pd.to_datetime(d.declarationDate).dt.tz_localize(None), freq='Q')
    return d[['county', 'quarter']].drop_duplicates()


def weights():
    out = []
    for path in sorted((ROOT / 'data/sod').glob('*.csv')):
        s = pd.read_csv(path, dtype={'STCNTYBR': str})
        s = s[s.DEPSUMBR > 0].assign(county=s.STCNTYBR.str.zfill(5))
        g = s.groupby(['CERT', 'YEAR', 'county']).DEPSUMBR.sum().reset_index()
        g['w'] = g.DEPSUMBR / g.groupby(['CERT', 'YEAR']).DEPSUMBR.transform('sum')
        out.append(g[['CERT', 'YEAR', 'county', 'w']])
    return pd.concat(out).rename(columns={'CERT': 'bank', 'YEAR': 'year'})


def exposure(frame, w, hits):
    by_quarter = hits.groupby('quarter').county.agg(set)
    result = []
    for t in sorted(frame.quarter.unique()):
        year = t.year if t.quarter == 4 else t.year - 1
        wt = w[w.year == year]
        if wt.empty:
            continue
        for name, window in [('flood_past', range(-3, 1)), ('flood_future', range(1, 5))]:
            counties = set().union(*(by_quarter.get(t + k, set()) for k in window))
            flag = wt.county.isin(counties).to_numpy()
            share = wt.assign(f=flag * wt.w).groupby('bank').f.sum()
            result.append(pd.DataFrame(dict(bank=share.index, quarter=t, feature=name, value=share.values)))
    out = pd.concat(result).pivot_table(index=['bank', 'quarter'], columns='feature', values='value').reset_index()
    out.columns.name = None
    return out


def boost(train, test, features):
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=24)
    model.fit(train[features], train.actual)
    return test.assign(prediction=model.predict(test[features]), lower=np.nan, upper=np.nan)  # no intervals here


if __name__ == '__main__':
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    banks = pd.read_csv(source / 'banks.csv')
    macro = pd.read_csv(source / 'macro.csv', index_col='quarter')
    macro.index = pd.PeriodIndex(macro.index, freq='Q')
    frame = panel(banks, macro)
    feats = exposure(frame, weights(), county_hits())
    feats.to_csv(out / 'flood_exposure.csv', index=False)
    frame = frame.merge(feats, on=['bank', 'quarter'], how='left')
    train, _, test = samples(frame)
    rows = []
    for label, extra in [('boosting', []), ('boosting+flood_past', ['flood_past']),
                         ('boosting+flood_past+future', ['flood_past', 'flood_future'])]:
        pred = boost(train, test, FEATURES + extra)
        rows.append(dict(model=label, **score(pred)))
        hit = pred[pred.flood_future.fillna(0) > 0.25]
        rows.append(dict(model=label + ' | future share>25%', **score(hit)))
    table = pd.DataFrame(rows).drop(columns='coverage_90')
    table.to_csv(out / 'flood_comparison.csv', index=False)
    cover = frame.assign(has=frame.flood_past.notna()).groupby(frame.quarter.dt.year).has.mean()
    cover.to_csv(out / 'flood_coverage_by_year.csv')
    print(table.round(3).to_string(index=False))
    print('share of bank-quarters with SOD weights by year\n', cover.round(3).to_string())
