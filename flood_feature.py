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
from sklearn.linear_model import LinearRegression

from backtest import FEATURES, panel, samples, score

ROOT = Path(__file__).resolve().parent
FLOOD_TYPES = {'Flood', 'Hurricane', 'Severe Storm', 'Severe Storm(s)', 'Coastal Storm', 'Tropical Storm', 'Typhoon'}


def county_hits():
    d = pd.read_csv(ROOT / 'data/fema/declarations.csv', dtype={'fipsStateCode': str, 'fipsCountyCode': str})
    d = d[d.incidentType.isin(FLOOD_TYPES) & (d.fipsCountyCode != '000')]
    d['county'] = d.fipsStateCode.str.zfill(2) + d.fipsCountyCode.str.zfill(3)
    d['quarter'] = pd.PeriodIndex(pd.to_datetime(d.declarationDate).dt.tz_localize(None), freq='Q')
    return d[['county', 'quarter']].drop_duplicates()


def county_claims():
    """NFIP paid claims (building + contents + ICC, dollars) per county and quarter of loss."""
    cols = ['countyCode', 'dateOfLoss', 'amountPaidOnBuildingClaim', 'amountPaidOnContentsClaim',
            'amountPaidOnIncreasedCostOfComplianceClaim']
    c = pd.read_parquet(ROOT / 'data/fema/nfip/NfipClaimsV3.parquet', columns=cols).dropna(subset=['countyCode', 'dateOfLoss'])
    c['paid'] = c[cols[2:]].astype(float).fillna(0).sum(axis=1)  # parquet stores decimals
    c['county'] = c.countyCode.astype(str).str.zfill(5)
    c['quarter'] = pd.PeriodIndex(pd.to_datetime(c.dateOfLoss, utc=True).dt.tz_localize(None), freq='Q')
    return c.groupby(['county', 'quarter']).paid.sum()


def weights():
    out = []
    for path in sorted((ROOT / 'data/sod').glob('*.csv')):
        s = pd.read_csv(path, dtype={'STCNTYBR': str})
        s = s[s.DEPSUMBR > 0].assign(county=s.STCNTYBR.str.zfill(5))
        g = s.groupby(['CERT', 'YEAR', 'county']).DEPSUMBR.sum().reset_index()
        g['w'] = g.DEPSUMBR / g.groupby(['CERT', 'YEAR']).DEPSUMBR.transform('sum')
        out.append(g[['CERT', 'YEAR', 'county', 'w']])
    return pd.concat(out).rename(columns={'CERT': 'bank', 'YEAR': 'year'})


def exposure(frame, w, hits, claims=None):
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
            if claims is not None:
                # Deposit-weighted log NFIP dollars paid in the bank's counties over the window.
                paid = sum(claims.get(t + k, pd.Series(dtype=float)).reindex(wt.county).fillna(0).to_numpy()
                           for k in window)
                value = wt.assign(f=wt.w * np.log1p(paid)).groupby('bank').f.sum()
                result.append(pd.DataFrame(dict(bank=value.index, quarter=t, feature=name.replace('flood', 'nfip'),
                                                value=value.values)))
    out = pd.concat(result).pivot_table(index=['bank', 'quarter'], columns='feature', values='value').reset_index()
    out.columns.name = None
    return out


def boost(train, test, features, kind='boosting'):
    if kind == 'boosting':
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=24)
    else:  # OLS cannot take missing values: rows without SOD weights get zero exposure
        model = LinearRegression()
        train, test = train.fillna({f: 0 for f in features}), test.fillna({f: 0 for f in features})
    model.fit(train[features], train.actual)
    return test.assign(prediction=model.predict(test[features]), lower=np.nan, upper=np.nan)  # no intervals here


if __name__ == '__main__':
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    banks = pd.read_csv(source / 'banks.csv')
    macro = pd.read_csv(source / 'macro.csv', index_col='quarter')
    macro.index = pd.PeriodIndex(macro.index, freq='Q')
    frame = panel(banks, macro)
    claims = county_claims()
    claims = {q: g.droplevel('quarter') for q, g in claims.groupby(level='quarter')}
    feats = exposure(frame, weights(), county_hits(), claims)
    feats.to_csv(out / 'flood_exposure.csv', index=False)
    frame = frame.merge(feats, on=['bank', 'quarter'], how='left')
    train, _, test = samples(frame)
    rows = []
    specs = [(kind, extra) for kind in ['boosting', 'pooled_ols'] for extra in
             [[], ['flood_past'], ['flood_past', 'flood_future'], ['nfip_past'], ['nfip_past', 'nfip_future']]]
    for kind, extra in specs:
        label = '+'.join([kind] + extra)
        pred = boost(train, test, FEATURES + extra, kind)
        rows.append(dict(model=label, **score(pred)))
        hit = pred[pred.flood_future.fillna(0) > 0.25]
        rows.append(dict(model=label + ' | future share>25%', **score(hit)))
    table = pd.DataFrame(rows).drop(columns='coverage_90')
    table.to_csv(out / 'flood_comparison.csv', index=False)
    cover = frame.assign(has=frame.flood_past.notna()).groupby(frame.quarter.dt.year).has.mean()
    cover.to_csv(out / 'flood_coverage_by_year.csv')
    print(table.round(3).to_string(index=False))
    print('share of bank-quarters with SOD weights by year\n', cover.round(3).to_string())
