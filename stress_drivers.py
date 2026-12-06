"""What drives boosting's stress response? Exact two-group Shapley split of the severely-adverse shift into the
unemployment path and the GDP-growth path, plus how the shift varies with bank size and recent losses, and
partial dependence of the four-quarter prediction on peak unemployment.
Usage: python stress_drivers.py data/empirical-through-2026Q3 results/empirical-through-2026Q3-chronos"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from backtest import MACRO, FEATURES, fit_models, panel, samples

source, out = Path(sys.argv[1]), Path(sys.argv[2])
banks = pd.read_csv(source / 'banks.csv')
macro = pd.read_csv(source / 'macro.csv', index_col='quarter'); macro.index = pd.PeriodIndex(macro.index, freq='Q')
frame = panel(banks, macro)
train, _, _ = samples(frame)
models = fit_models(train)
scen = pd.read_csv(Path(__file__).resolve().parent / 'scenarios/fed_2026.csv')
origin = pd.Period('2025Q4')
base = frame[frame.quarter == origin].dropna(subset=FEATURES[:2]).copy()
def with_path(df, var_paths):
    df = df.copy()
    for var, values in var_paths.items():
        for h, v in enumerate(values, 1):
            df[f'{var}_{h}'] = v
    return df
path = {s: {m: g[m].tolist() for m in MACRO} for s, g in scen.groupby('scenario')}
B, A = path['baseline'], path['severely_adverse']
rows = []
for name in ['boosting', 'pooled_ols']:
    f = models[name]
    p_bb = f(with_path(base, B)); p_aa = f(with_path(base, A))
    p_ab = f(with_path(base, {'unemployment': A['unemployment'], 'gdp_growth': B['gdp_growth']}))
    p_ba = f(with_path(base, {'unemployment': B['unemployment'], 'gdp_growth': A['gdp_growth']}))
    unemp = 0.5 * ((p_ab - p_bb) + (p_aa - p_ba)); gdp = 0.5 * ((p_ba - p_bb) + (p_aa - p_ab))
    d = base[['bank', 'loans', 'trailing_rate', 'log_loans']].assign(model=name, total=1e4 * (p_aa - p_bb),
                                                                   unemployment=1e4 * unemp, gdp=1e4 * gdp)
    rows.append(d)
d = pd.concat(rows)
d.to_csv(out / 'stress_drivers_by_bank.csv', index=False)
w = lambda x, c: np.average(x[c], weights=x.loans)
summary = d.groupby('model').apply(lambda x: pd.Series({
    'median_total_bp': x.total.median(), 'median_unemployment_bp': x.unemployment.median(), 'median_gdp_bp': x.gdp.median(),
    'lw_total_bp': w(x, 'total'), 'lw_unemployment_bp': w(x, 'unemployment'), 'lw_gdp_bp': w(x, 'gdp'),
    'share_unemployment_positive': (x.unemployment > 0).mean(), 'share_gdp_positive': (x.gdp > 0).mean()}), include_groups=False)
print(summary.round(2).to_string())
b = d[d.model == 'boosting'].copy()
b['size'] = pd.qcut(b.loans, 4, labels=['smallest', 'Q2', 'Q3', 'largest'])
b['recent_losses'] = pd.qcut(b.trailing_rate.rank(method='first'), 4, labels=['lowest', 'Q2', 'Q3', 'highest'])
het = pd.concat({'by size': b.groupby('size', observed=True).total.median(),
                 'by trailing loss rate': b.groupby('recent_losses', observed=True).total.median()})
print(het.round(1).to_string())
# Partial dependence: median boosting prediction when the unemployment path is a flat line at u (GDP baseline).
pd_rows = []
for u in [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 12, 14]:
    x = with_path(base, {'unemployment': [u] * 4, 'gdp_growth': B['gdp_growth']})
    pd_rows.append(dict(unemployment=u, boosting_median_bp=1e4 * np.median(models['boosting'](x)),
                        boosting_lw_bp=1e4 * np.average(models['boosting'](x), weights=x.loans),
                        ols_lw_bp=1e4 * np.average(models['pooled_ols'](x), weights=x.loans)))
pdp = pd.DataFrame(pd_rows); pdp.to_csv(out / 'stress_partial_dependence.csv', index=False)
print(pdp.round(1).to_string(index=False))
train_u = train[[f'unemployment_{h}' for h in range(1, 5)]].max(axis=1)
print('fit-window max unemployment path value: %.1f; share of fit rows with peak >= 9: %.3f' % (train_u.max(), (train_u >= 9).mean()))
pd.concat([summary.assign(table='decomposition'), het.rename('median_total_bp').to_frame().assign(table='heterogeneity')]).to_csv(out / 'stress_drivers_summary.csv')
