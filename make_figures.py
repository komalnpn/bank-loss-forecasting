"""Figures for the Chronos-2 comparison. Usage: python make_figures.py results/empirical-through-2026Q3-chronos"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(sys.argv[1]); fig_dir = out / 'figures'; fig_dir.mkdir(exist_ok=True)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COLORS = {'chronos2': '#257de0', 'boosting': '#f47230', 'chronos2_lora': '#00b894', 'pooled_ols': '#f2a600'}
NAMES = {'chronos2': 'Chronos-2 zero-shot', 'boosting': 'Gradient boosting', 'chronos2_lora': 'Chronos-2 LoRA',
         'pooled_ols': 'Pooled OLS', 'bank_mean': 'Bank mean'}
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True, 'legend.frameon': False})

f = pd.concat([pd.read_csv(out / 'forecasts.csv')] + [pd.read_csv(p) for p in sorted(out.glob('chronos2*_forecasts.csv'))])
f = f[f.groupby(['bank', 'quarter']).model.transform('nunique') == f.model.nunique()]
f['t'] = pd.PeriodIndex(f.quarter, freq='Q').to_timestamp()
models = ['chronos2', 'chronos2_lora', 'boosting', 'pooled_ols']


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords='offset points', va='center', color=INK, fontsize=9.5)
    ax.plot([x], [y], 'o', color=color, ms=6, mec='white', mew=1.5, zorder=5)


# 1. Industry (loan-weighted) and median-bank four-quarter loss rate, actual vs predicted, by forecast origin.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
for ax, how in zip(axes, ['weighted', 'median']):
    def agg(g, col):
        return np.average(g[col], weights=g.loans) * 1e4 if how == 'weighted' else g[col].median() * 1e4
    act = f[f.model == 'chronos2'].groupby('t').apply(lambda g: agg(g, 'actual'))
    if how == 'weighted':
        z = f[f.model == 'chronos2'].groupby('t')
        lo, hi = z.apply(lambda g: agg(g, 'lower')), z.apply(lambda g: agg(g, 'upper'))
        ax.fill_between(lo.index, lo, hi, color=COLORS['chronos2'], alpha=.12, lw=0,
                        label='Chronos-2 90% band (loan-weighted average of bank bands)')
    for m in models:
        s = f[f.model == m].groupby('t').apply(lambda g: agg(g, 'prediction'))
        ax.plot(s.index, s, color=COLORS[m], lw=2, label=NAMES[m])
    ax.plot(act.index, act, color=INK, lw=2.5, label='Realized')
    label_end(ax, act.index[-1], act.iloc[-1], 'Realized', INK)
    ax.set_title('Loan-weighted (all bank loans)' if how == 'weighted' else 'Median bank', loc='left', color=INK)
    ax.set_ylabel('Net charge-offs over next 4 quarters (bp of loans)')
    ax.set_xlabel('Forecast origin quarter')
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
axes[0].legend(loc='upper left', fontsize=9)
fig.suptitle('Four-quarter loss rate: realized vs each model, holdout origins 2019Q4–2025Q3',
             x=.01, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(fig_dir / 'fig1_aggregate_forecasts.png', dpi=200); plt.close(fig)

# 2. Example banks: largest bank, a volatile mid-size bank, a typical community bank, a small bank.
z = f[f.model == 'chronos2']
stats = z.groupby('bank').agg(loans=('loans', 'median'), sd=('actual', 'std'), n=('actual', 'size'))
stats = stats[stats.n == 24]
picks = [stats.loans.idxmax(),
         (lambda m: (m.sd - m.sd.quantile(.8)).abs().idxmin())(stats[(stats.loans > 5e6) & (stats.loans < 5e7)]),
         (stats.loans - stats.loans.median()).abs().idxmin(),
         stats[stats.loans < stats.loans.quantile(.25)].sd.sort_values().index[len(stats[stats.loans < stats.loans.quantile(.25)]) * 9 // 10]]
titles = ['Largest bank', 'Mid-size bank with above-typical swings', 'Typical (median-size) bank', 'Small bank, high variability']
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for ax, bank, title in zip(axes.flat, picks, titles):
    g = f[f.bank == bank]
    c = g[g.model == 'chronos2'].sort_values('t')
    ax.fill_between(c.t, c.lower * 1e4, c.upper * 1e4, color=COLORS['chronos2'], alpha=.12, lw=0, label='Chronos-2 90% band')
    for m in ['chronos2', 'boosting']:
        s = g[g.model == m].sort_values('t')
        ax.plot(s.t, s.prediction * 1e4, color=COLORS[m], lw=2, label=NAMES[m])
    ax.plot(c.t, c.actual * 1e4, color=INK, lw=2.5, label='Realized')
    ax.set_title(f'{title} (FDIC cert {bank}, loans ${c.loans.median() / 1e6:,.1f}bn)', loc='left', color=INK, fontsize=11)
    ax.set_ylabel('bp of loans')
axes[0, 0].legend(loc='upper right', fontsize=9)
fig.suptitle('Example banks: realized vs predicted four-quarter loss rate', x=.01, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(fig_dir / 'fig2_example_banks.png', dpi=200); plt.close(fig)

# 3. Fed 2026 scenario: severely adverse minus baseline, per model.
s = pd.concat([pd.read_csv(out / 'fed_scenario.csv')] + [pd.read_csv(p) for p in sorted(out.glob('chronos2*_fed_scenario.csv'))])
p = s.pivot_table(index=['bank', 'loans', 'model'], columns='scenario', values='prediction').reset_index()
p['d'] = (p.severely_adverse - p.baseline) * 1e4
order = ['pooled_ols', 'boosting', 'chronos2_lora', 'chronos2']
fig, ax = plt.subplots(figsize=(11, 4.6))
for i, m in enumerate(order):
    d = p[p.model == m]
    q10, q25, q50, q75, q90 = d.d.quantile([.1, .25, .5, .75, .9])
    lw = np.average(d.d, weights=d.loans)
    ax.plot([q10, q90], [i, i], color=COLORS[m], lw=2, solid_capstyle='round')
    ax.plot([q25, q75], [i, i], color=COLORS[m], lw=9, solid_capstyle='round', alpha=.55)
    ax.plot([q50], [i], 'o', color=COLORS[m], ms=10, mec='white', mew=2, zorder=3)
    ax.plot([lw], [i], 'D', color=INK, ms=7, mec='white', mew=1.5, zorder=2)
    ax.annotate(f'median {q50:.0f} bp · loan-weighted {lw:.0f} bp · {100 * (d.d < 0).mean():.0f}% lower under stress',
                (max(q90, lw), i), xytext=(10, 0), textcoords='offset points', va='center', fontsize=9.5, color=INK)
ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
ax.axvline(0, color=INK2, lw=1)
ax.set_xlim(-15, 230)
ax.set_xlabel('Extra four-quarter loss under the Fed 2026 severely adverse path (bp of loans), 2025Q4 banks')
ax.plot([], [], 'o', color=INK2, ms=8, label='median bank'); ax.plot([], [], 'D', color=INK, ms=6, label='loan-weighted')
ax.plot([], [], color=INK2, lw=6, alpha=.5, label='25th–75th pct'); ax.plot([], [], color=INK2, lw=2, label='10th–90th pct')
ax.legend(loc='lower right', fontsize=9)
ax.set_title('How much each model raises losses when unemployment rises to 9% and GDP falls', loc='left', color=INK)
fig.tight_layout(); fig.savefig(fig_dir / 'fig3_scenario_response.png', dpi=200); plt.close(fig)
print('picked banks', picks)
