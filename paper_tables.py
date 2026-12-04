"""Draft paper tables from a results directory that holds all five models' outputs.

Usage: python paper_tables.py results/empirical-through-2026Q3-chronos
Adds Table 5 when results/flood-through-2026Q3/flood_comparison.csv exists.
Writes tables.md plus one CSV per table into <results>/paper_tables/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {'bank_mean': 'Historical bank mean', 'pooled_ols': 'Pooled OLS', 'boosting': 'Gradient boosting',
         'chronos2': 'Chronos-2 zero-shot', 'chronos2_lora': 'Chronos-2 LoRA',
         'hybrid_boosting': 'Hybrid: Chronos-2 + boosting response', 'hybrid_pooled_ols': 'Hybrid: Chronos-2 + OLS response'}
SHOCK = ['2019Q4', '2020Q1', '2020Q2']


def load(out):
    f = pd.concat([pd.read_csv(out / 'forecasts.csv')] +
                  [pd.read_csv(p) for p in sorted(out.glob('chronos2*_forecasts.csv'))] +
                  [pd.read_csv(p) for p in sorted(out.glob('hybrid_*_forecasts.csv'))], ignore_index=True)
    k = f.groupby(['bank', 'quarter']).model.transform('nunique')
    f = f[k == f.model.nunique()].copy()
    f['err'] = (f.prediction - f.actual) * 1e4
    f['ae'] = f.err.abs()
    f['cov'] = ((f.actual >= f.lower) & (f.actual <= f.upper)).where(f.lower.notna())  # no bands for hybrids
    return f


def accuracy(f):
    g = f.groupby('model')
    t = pd.DataFrame({'MAE (bp)': g.ae.mean(), 'Median AE (bp)': g.ae.median(),
                      'RMSE (bp)': g.err.apply(lambda e: np.sqrt((e ** 2).mean())),
                      'Loan-weighted MAE (bp)': g[['ae', 'loans']].apply(lambda x: np.average(x.ae, weights=x.loans)),
                      'MAE, shock origins 2019Q4-2020Q2 (bp)': f[f.quarter.isin(SHOCK)].groupby('model').ae.mean(),
                      'MAE, other origins (bp)': f[~f.quarter.isin(SHOCK)].groupby('model').ae.mean(),
                      'Origins with lowest MAE': f.groupby(['quarter', 'model']).ae.mean().unstack().idxmin(axis=1)
                      .value_counts().reindex(g.ae.mean().index).fillna(0).astype(int),
                      '90% split coverage': g['cov'].mean()})
    return t.sort_values('MAE (bp)')


def by_size(f):
    f = f.assign(size=pd.qcut(f.loans, 4, labels=['Smallest 25%', '25-50%', '50-75%', 'Largest 25%']))
    return f.pivot_table(index='model', columns='size', values='ae', aggfunc='mean', observed=True)


def intervals(out):
    i = pd.read_csv(out / 'interval_metrics.csv')
    i = i[i.origin == 'all']
    cov = i.pivot(index='model', columns='variant', values='coverage')
    width_col = [c for c in i.columns if c.startswith('width') or c.startswith('mean_width')][0]
    width = i.pivot(index='model', columns='variant', values=width_col)
    return cov.add_suffix(' coverage').join(width.add_suffix(' width (bp)'))


def scenario(out):
    s = pd.concat([pd.read_csv(out / 'fed_scenario.csv')] +
                  [pd.read_csv(p) for p in sorted(out.glob('chronos2*_fed_scenario.csv'))] +
                  [pd.read_csv(p) for p in sorted(out.glob('hybrid_fed_scenario.csv'))], ignore_index=True)
    p = s.pivot_table(index=['bank', 'loans', 'model'], columns='scenario', values='prediction').reset_index()
    p['d'] = (p.severely_adverse - p.baseline) * 1e4
    g = p.groupby('model')
    return pd.DataFrame({'Median shift (bp)': g.d.median(), '10th pct (bp)': g.d.quantile(.1),
                         '90th pct (bp)': g.d.quantile(.9),
                         'Loan-weighted shift (bp)': g[['d', 'loans']].apply(lambda x: np.average(x.d, weights=x.loans)),
                         'Share with lower adverse loss': g.d.apply(lambda d: (d < 0).mean()),
                         'Implied extra losses ($bn)': g[['d', 'loans']].apply(lambda x: (x.d / 1e4 * x.loans).sum() * 1000 / 1e9)})


def markdown(t):
    cell = lambda v: f'{v:,.2f}' if isinstance(v, (float, np.floating)) else str(v)
    head = [t.index.name or ''] + [str(c) for c in t.columns]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    ints = [pd.api.types.is_integer_dtype(t[c]) for c in t.columns]
    for i, (_, row) in zip(t.index, t.iterrows()):
        values = [f'{int(v):,}' if is_int else cell(v) for v, is_int in zip(row, ints)]
        lines.append('| ' + ' | '.join([str(i)] + values) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    dest = out / 'paper_tables'
    dest.mkdir(exist_ok=True)
    f = load(out)
    tables = {'Table 1. Holdout accuracy, common sample of %d bank-origins, %d banks, origins %s-%s'
              % (len(f) // f.model.nunique(), f.bank.nunique(), f.quarter.min(), f.quarter.max()): accuracy(f),
              'Table 2. MAE (bp) by origin loan-size quartile': by_size(f),
              'Table 3. 90% conformal intervals by method': intervals(out),
              'Table 4. Fed 2026 severely adverse minus baseline, 2025Q4 origin': scenario(out)}
    flood = out.parent / 'flood-through-2026Q3' / 'flood_comparison.csv'
    if flood.exists():  # written by flood_feature.py
        t = pd.read_csv(flood).set_index('model')[['rows', 'banks', 'mae_bp', 'rmse_bp', 'loan_weighted_mae_bp']]
        t.columns = ['Bank-origins', 'Banks', 'MAE (bp)', 'RMSE (bp)', 'Loan-weighted MAE (bp)']
        t.index = (t.index.str.replace(' | future share>25%', ', rows with >25% of deposits later declared', regex=False)
                   .str.replace('boosting', 'Boosting', regex=False).str.replace('pooled_ols', 'Pooled OLS', regex=False)
                   .str.replace('+', ' + ', regex=False))
        tables['Table 5. Boosting and OLS with deposit-weighted flood exposure (FEMA declarations: flood_*; NFIP paid claims: nfip_*)'] = t
    if (out / 'diebold_mariano.csv').exists():  # written by significance.py
        d = pd.read_csv(out / 'diebold_mariano.csv')
        d = d[d.versus.isin(['boosting', 'chronos2']) & (d.model != d.versus)]
        d['cell'] = d.apply(lambda r: f'{r.mean_diff:+,.1f} (p={r.p_two_sided:.3f})', axis=1)
        t = d.pivot_table(index=['model', 'versus'], columns='loss', values='cell', aggfunc='first')
        t.index = [f'{NAMES.get(a, a)} vs {NAMES.get(b, b)}' for a, b in t.index]
        tables['Table 6. Diebold-Mariano: mean loss difference per origin (negative = first model better), HAC p-value'] = t
        m = pd.read_csv(out / 'model_confidence_set.csv').set_index('loss')
        for c in m.columns:
            m[c] = m[c].fillna('').map(lambda v: ', '.join(NAMES.get(x.split(' (')[0], x.split(' (')[0]) +
                                                         (' (' + x.split(' (')[1] if ' (' in x else '') for x in v.split(', ')) if v else '')
        m.columns = ['90% model confidence set', 'Eliminated, in order (MCS p-value)']
        tables['Table 7. Model confidence set (Tmax, block bootstrap over origins)'] = m
    md = []
    for i, (title, t) in enumerate(tables.items(), 1):
        t = t.rename(index=NAMES)
        t.to_csv(dest / f'table{i}.csv')
        md += [f'### {title}', '', markdown(t), '']
    (dest / 'tables.md').write_text('\n'.join(md))
    print('\n'.join(md))
