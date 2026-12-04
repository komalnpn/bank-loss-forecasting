"""Diebold-Mariano tests and a model confidence set on the common holdout sample.

Panel version: for each origin quarter, average the loss differential across banks (equal-weighted, or weighted
by origin loans), then test the mean of that 24-quarter series with a Newey-West variance using 3 lags, since
adjacent four-quarter targets overlap. Banks in one quarter share the macro path, so this treats the quarter,
not the bank, as the unit of independent information. Losses: absolute error and squared error (bp).
Model confidence set (Hansen, Lunde and Nason 2011, Tmax statistic) with a moving-block bootstrap over origins
(block length 4, 5,000 draws), alpha 0.10.
Usage: python significance.py results/empirical-through-2026Q3-chronos
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

out = Path(sys.argv[1])
f = pd.concat([pd.read_csv(out / 'forecasts.csv')] + [pd.read_csv(p) for p in sorted(out.glob('chronos2*_forecasts.csv'))])
for extra in out.glob('hybrid_*_forecasts.csv'):
    f = pd.concat([f, pd.read_csv(extra)])
f = f[f.groupby(['bank', 'quarter']).model.transform('nunique') == f.model.nunique()]
f['ae'] = (f.prediction - f.actual).abs() * 1e4
f['se'] = ((f.prediction - f.actual) * 1e4) ** 2
MODELS = sorted(f.model.unique())
LAGS, BLOCK, DRAWS, ALPHA = 3, 4, 5000, 0.10


def quarter_losses(loss, weighted):
    g = f.groupby(['quarter', 'model'])
    if weighted:
        s = g.apply(lambda x: np.average(x[loss], weights=x.loans), include_groups=False)
    else:
        s = g[loss].mean()
    return s.unstack()[MODELS]


def nw_var(d, lags=LAGS):
    d = d - d.mean(); n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v / n


def dm(L):
    rows = []
    for a, b in itertools.permutations(MODELS, 2):
        d = (L[a] - L[b]).to_numpy()
        stat = d.mean() / np.sqrt(nw_var(d))
        n = len(d)
        # Harvey-Leybourne-Newbold small-sample correction, t(n-1) reference, h = 4.
        h = 4
        stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        rows.append(dict(model=a, versus=b, mean_diff=d.mean(), dm_stat=stat, p_two_sided=2 * stats.t.sf(abs(stat), n - 1)))
    return pd.DataFrame(rows)


def mcs(L, seed=24):
    rng = np.random.default_rng(seed)
    n = len(L); alive = list(L.columns); out = []
    idx_blocks = [np.arange(s, s + BLOCK) % n for s in range(n)]
    boots = [np.concatenate([idx_blocks[i] for i in rng.integers(0, n, int(np.ceil(n / BLOCK)))])[:n] for _ in range(DRAWS)]
    X = L.to_numpy()
    while len(alive) > 1:
        cols = [L.columns.get_loc(m) for m in alive]
        x = X[:, cols]
        dbar = x.mean(0) - x.mean()  # each model vs the average of survivors
        bmeans = np.array([x[b].mean(0) - x[b].mean() for b in boots])
        var = ((bmeans - dbar) ** 2).mean(0)
        t = dbar / np.sqrt(var)
        tmax = t.max()
        tboot = ((bmeans - dbar) / np.sqrt(var)).max(1)
        p = (tboot >= tmax).mean()
        worst = alive[int(t.argmax())]
        out.append(dict(eliminated=worst, p_value=p))
        if p >= ALPHA:
            break
        alive.remove(worst)
    pvals = pd.DataFrame(out)
    pvals['mcs_p'] = pvals.p_value.cummax()  # MCS p-value of each eliminated model
    return alive if pvals.p_value.iloc[-1] >= ALPHA else alive, pvals


rows, sets = [], []
for loss in ['ae', 'se']:
    for weighted in [False, True]:
        L = quarter_losses(loss, weighted)
        label = f"{'absolute' if loss == 'ae' else 'squared'} error, {'loan-weighted' if weighted else 'equal-weighted'}"
        rows.append(dm(L).assign(loss=label))
        survivors, elim = mcs(L)
        sets.append(dict(loss=label, mcs_90=', '.join(survivors),
                         eliminated_in_order=', '.join(f'{r.eliminated} (p={r.mcs_p:.3f})' for r in elim.itertuples()
                                                      if r.eliminated not in survivors)))
dmt = pd.concat(rows)
dmt.to_csv(out / 'diebold_mariano.csv', index=False)
pd.DataFrame(sets).to_csv(out / 'model_confidence_set.csv', index=False)
key = dmt[dmt.model.str.startswith('chronos2') | dmt.model.str.startswith('hybrid')]
print(key[key.versus.isin(['boosting', 'pooled_ols', 'chronos2'])].round(3).to_string(index=False))
print(pd.DataFrame(sets).to_string(index=False))
