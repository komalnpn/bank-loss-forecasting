"""Do banks hit by floods lose more than the models predict? Holdout residuals by realized flood exposure.

Residual = actual - prediction (bp of origin loans) on the common holdout sample. Exposure is the realized
next-four-quarter measure from flood_feature.py (nfip_future: deposit-weighted log NFIP paid claims;
flood_future: deposit share in declared counties). Also checks named storms by origin quarter.
Usage: python flood_residuals.py results/empirical-through-2026Q3-chronos results/flood-through-2026Q3
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

res, flood = Path(sys.argv[1]), Path(sys.argv[2])
f = pd.concat([pd.read_csv(res / 'forecasts.csv')] + [pd.read_csv(p) for p in sorted(res.glob('chronos2*_forecasts.csv'))])
f = f[f.model.isin(['boosting', 'chronos2', 'pooled_ols'])]
x = f.merge(pd.read_csv(flood / 'flood_exposure.csv'), on=['bank', 'quarter'], how='inner')
x['resid'] = (x.actual - x.prediction) * 1e4
x['actual_bp'] = x.actual * 1e4
claims = x.drop_duplicates(['bank', 'quarter']).nfip_future
cuts = [-np.inf, 0, claims[claims > 0].quantile(.5), claims[claims > 0].quantile(.9), claims[claims > 0].quantile(.99), np.inf]
x['claims_band'] = pd.cut(x.nfip_future, cuts, labels=['none', 'low (<p50)', 'mid (p50-p90)', 'high (p90-p99)', 'extreme (top 1%)'])
x['decl_band'] = pd.cut(x.flood_future, [-0.01, 0, .5, .99, 1.0], labels=['0', '0-50%', '50-99%', '100%'])
out = []
for band in ['claims_band', 'decl_band']:
    g = x.groupby([band, 'model'], observed=True)
    t = pd.DataFrame({'rows': g.size(), 'mean_actual_bp': g.actual_bp.mean(), 'mean_resid_bp': g.resid.mean(),
                      'median_resid_bp': g.resid.median(), 'share_underpredicted': g.resid.apply(lambda r: (r > 0).mean())})
    t = t.reset_index().rename(columns={band: 'band'}).assign(measure=band)
    out.append(t)
table = pd.concat(out)
table.to_csv(flood / 'flood_residuals.csv', index=False)
print(table.round(2).to_string(index=False))
# Bank-level slope: residual on exposure with origin fixed effects (demeaned by origin), boosting.
b = x[x.model == 'boosting'].copy()
for c in ['resid', 'nfip_future', 'flood_future']:
    b[c + '_d'] = b[c] - b.groupby('quarter')[c].transform('mean')
for c in ['nfip_future', 'flood_future']:
    slope = (b[c + '_d'] * b.resid_d).sum() / (b[c + '_d'] ** 2).sum()
    # Cluster by bank for a rough standard error.
    u = (b[c + '_d'] * (b.resid_d - slope * b[c + '_d'])).groupby(b.bank).sum()
    se = np.sqrt((u ** 2).sum()) / (b[c + '_d'] ** 2).sum()
    print(f'boosting residual on {c} within origin: slope {slope:.3f} bp per unit, bank-clustered SE {se:.3f}, '
          f'sd of exposure {b[c].std():.2f}')
