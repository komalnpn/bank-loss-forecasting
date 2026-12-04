"""Hybrid stress model: Chronos-2 for the level, a macro model (boosting or OLS) for the response to the macro path.

hybrid = Chronos-2 prediction with no macro news + [macro model(path) - macro model(no-change path)].
Backtest: the no-change path holds unemployment and GDP growth at their origin values for h = 1..4
(chronos2_nochange_forecasts.cs_ from chronos_nochange.py); path = the realized path. Boosting and OLS are refit
exactly as in backtest.py (same rows, settings and seed) and must reproduce forecasts.csv.
Fed scenario: hybrid(s) = Chronos-2(baseline) + macro model(s) - macro model(baseline).
Usage: python hybrid.py data/empirical-through-2026Q3 results/empirical-through-2026Q3-chronos
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import MACRO, fit_models, panel, samples

source, out = Path(sys.argv[1]), Path(sys.argv[2])
banks = pd.read_csv(source / 'banks.csv')
macro = pd.read_csv(source / 'macro.csv', index_col='quarter'); macro.index = pd.PeriodIndex(macro.index, freq='Q')
frame = panel(banks, macro)
train, _, test = samples(frame)
models = fit_models(train)
ref = pd.read_csv(out / 'forecasts.csv')
nochange = test.copy()
for m in MACRO:
    v = nochange.quarter.map(macro[m]).to_numpy()
    for h in range(1, 5):
        nochange[f'{m}_{h}'] = v
for name in ['boosting', 'pooled_ols']:
    check = test[['bank', 'quarter']].assign(p=models[name](test), quarter=test.quarter.astype(str)).merge(
        ref[ref.model == name], on=['bank', 'quarter'])
    assert np.allclose(check.p, check.prediction), f'{name} refit does not reproduce forecasts.csv'

nc_path = out / 'chronos2_nochange_forecasts.cs_'
if nc_path.exists():
    nc = pd.read_csv(nc_path)[['bank', 'quarter', 'prediction']].rename(columns={'prediction': 'chronos_nc'})
    rows = []
    for name in ['boosting', 'pooled_ols']:
        resp = test[['bank', 'quarter', 'loans', 'actual']].assign(
            response=models[name](test) - models[name](nochange), quarter=test.quarter.astype(str))
        h = resp.merge(nc, on=['bank', 'quarter'])
        h = h.assign(model=f'hybrid_{name}', prediction=h.chronos_nc + h.response, lower=np.nan, upper=np.nan)
        h[['bank', 'quarter', 'loans', 'actual', 'model', 'prediction', 'lower', 'upper']].to_csv(
            out / f'hybrid_{name}_forecasts.csv', index=False)
        rows.append(dict(model=f'hybrid_{name}', mean_response_bp=1e4 * h.response.mean()))
    z = pd.read_csv(out / 'chronos2_forecasts.csv').merge(nc, on=['bank', 'quarter'])
    rows.append(dict(model='chronos2 own response', mean_response_bp=1e4 * (z.prediction - z.chronos_nc).mean()))
    print(pd.DataFrame(rows).round(2).to_string(index=False))

# Fed scenario
fs = pd.read_csv(out / 'fed_scenario.csv')
cs = pd.read_csv(out / 'chronos2_fed_scenario.csv')
base = cs[cs.scenario == 'baseline'][['bank', 'prediction']].rename(columns={'prediction': 'chronos_base'})
res = []
for name in ['boosting', 'pooled_ols']:
    p = fs[fs.model == name].pivot_table(index=['bank', 'quarter', 'loans'], columns='scenario', values='prediction').reset_index()
    p = p.merge(base, on='bank')
    for scen in ['baseline', 'severely_adverse']:
        res.append(p[['bank', 'quarter', 'loans']].assign(scenario=scen, model=f'hybrid_{name}',
                                                          prediction=p.chronos_base + p[scen] - p.baseline))
hs = pd.concat(res)
hs.to_csv(out / 'hybrid_fed_scenario.csv', index=False)
d = hs.pivot_table(index=['bank', 'loans', 'model'], columns='scenario', values='prediction').reset_index()
d['shift'] = (d.severely_adverse - d.baseline) * 1e4
print(d.groupby('model').apply(lambda x: pd.Series({'baseline_lw_bp': 1e4 * np.average(x.baseline, weights=x.loans),
      'adverse_lw_bp': 1e4 * np.average(x.severely_adverse, weights=x.loans), 'median_shift_bp': x['shift'].median(),
      'lw_shift_bp': np.average(x['shift'], weights=x.loans)}), include_groups=False).round(1))
