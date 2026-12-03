"""Alternative conformal intervals and a common-sample comparison for every model in a results directory.

Reads forecasts.csv and calibration_forecasts.csv from backtest.py, plus chronos2_forecasts.csv and
chronos2_calibration.csv when present. Settings come from specs/comparison.json (prespecified.interval_variants).

Writes, in the same directory:
  interval_forecasts.csv  one row per bank, origin, model and variant with lower and upper bounds
  interval_metrics.csv    per model, variant and origin ('all' pools origins): coverage, width, interval score,
                          with an origin-bootstrap band for overall coverage
  common_metrics.csv      point metrics recomputed on the bank-origins that every model scored

Usage: python intervals.py results/empirical-through-2026Q3
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import score, split_radius

SPEC = json.loads((Path(__file__).parent / 'specs/comparison.json').read_text())['prespecified']['interval_variants']
LEVEL = 0.9
LAG = SPEC['adaptive_aci']['feedback_lag_quarters']


def load(out):
    holdout = [pd.read_csv(out / 'forecasts.csv')]
    calibration = [pd.read_csv(out / 'calibration_forecasts.csv')]
    for path in sorted(out.glob('chronos2*_forecasts.csv')):  # zero-shot and any fine-tuned variants
        holdout.append(pd.read_csv(path))
        calibration.append(pd.read_csv(path.with_name(path.name.replace('_forecasts', '_calibration'))))
    holdout, calibration = pd.concat(holdout, ignore_index=True), pd.concat(calibration, ignore_index=True)
    for frame in (holdout, calibration):
        frame['quarter'] = pd.PeriodIndex(frame.quarter, freq='Q')
        if frame.duplicated(['bank', 'quarter', 'model']).any():
            raise ValueError('Duplicate bank, origin and model')
    return holdout, calibration


def split(cal, test):
    r = split_radius(cal.prediction - cal.actual, LEVEL)
    return np.full(len(test), r)


def normalized(cal, test):
    floor = cal.rate_volatility.quantile(.10)
    fill = cal.rate_volatility.median()
    scale = lambda f: np.maximum(f.rate_volatility.fillna(fill), floor).to_numpy()
    r = split_radius((cal.prediction - cal.actual).abs() / scale(cal), LEVEL)
    return r * scale(test)


def mondrian(cal, test):
    edges = np.quantile(cal.log_loans, [.25, .5, .75])
    group = lambda f: np.searchsorted(edges, f.log_loans.to_numpy(), side='right')
    cal_group, test_group = group(cal), group(test)
    radius = np.full(len(test), np.inf)
    residuals = (cal.prediction - cal.actual).to_numpy()
    for g in range(4):
        radius[test_group == g] = split_radius(residuals[cal_group == g], LEVEL)
    return radius


def adaptive(cal, test):
    """ACI with delayed feedback: origin t sees only outcomes of origins <= t - LAG."""
    gamma, alpha = SPEC['adaptive_aci']['gamma'], SPEC['adaptive_aci']['start_alpha']
    scores = list(np.abs(cal.prediction - cal.actual))
    radius = np.empty(len(test))
    test = test.reset_index(drop=True)
    origins = sorted(test.quarter.unique())
    seen = {}
    for origin in origins:
        matured = origin - LAG
        if matured in seen:
            miss_rate = seen[matured]
            alpha = alpha + gamma * ((1 - LEVEL) - miss_rate)
        released = test[test.quarter <= matured]
        pool = np.sort(np.r_[scores, np.abs(released.prediction - released.actual)])
        if alpha <= 0:
            r = np.inf
        elif alpha >= 1:
            r = 0.0
        else:
            rank = int(np.ceil((1 - alpha) * (len(pool) + 1)))
            r = pool[rank - 1] if rank <= len(pool) else np.inf
        rows = (test.quarter == origin).to_numpy()
        radius[rows] = r
        current = test[rows]
        seen[origin] = float(((current.actual < current.prediction - r) | (current.actual > current.prediction + r)).mean())
    return radius


VARIANTS = dict(split=split, normalized=normalized, mondrian_size=mondrian, adaptive_aci=adaptive)


def intervals(holdout, calibration):
    out = []
    for model, test in holdout.groupby('model'):
        cal = calibration[calibration.model == model]
        if cal.empty:
            raise ValueError(f'No calibration predictions for {model}')
        test = test.sort_values(['quarter', 'bank']).reset_index(drop=True)
        for name, method in VARIANTS.items():
            r = method(cal, test)
            out.append(test[['bank', 'quarter', 'loans', 'actual', 'model', 'prediction']].assign(
                variant=name, lower=test.prediction - r, upper=test.prediction + r))
    return pd.concat(out, ignore_index=True)


def interval_stats(group):
    alpha = 1 - LEVEL
    width = group.upper - group.lower
    below = (group.lower - group.actual).clip(lower=0)
    above = (group.actual - group.upper).clip(lower=0)
    winkler = width + (2 / alpha) * (below + above)
    covered = (group.lower <= group.actual) & (group.actual <= group.upper)
    return dict(rows=len(group), coverage=covered.mean(), width_bp=1e4 * width.mean(),
                median_width_bp=1e4 * width.median(),
                interval_score_bp=1e4 * winkler.mean())


def origin_bootstrap(group, draws, seed):
    covered = ((group.lower <= group.actual) & (group.actual <= group.upper))
    per = covered.groupby(group.quarter).agg(['sum', 'size'])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(per), size=(draws, len(per)))
    rates = per['sum'].to_numpy()[pick].sum(1) / per['size'].to_numpy()[pick].sum(1)
    return np.quantile(rates, [.05, .95])


def metrics(table):
    rows = []
    for (model, variant), group in table.groupby(['model', 'variant']):
        low, high = origin_bootstrap(group, 2000, 24)
        rows.append(dict(model=model, variant=variant, origin='all', **interval_stats(group),
                         coverage_band_low=low, coverage_band_high=high))
        for origin, sub in group.groupby('quarter'):
            rows.append(dict(model=model, variant=variant, origin=str(origin), **interval_stats(sub)))
    return pd.DataFrame(rows)


def common(holdout):
    models = holdout.model.nunique()
    counts = holdout.groupby(['bank', 'quarter']).model.transform('nunique')
    shared = holdout[counts == models]
    rows = []
    for model, group in shared.groupby('model'):
        rows.append(dict(model=model, origin='all', **score(group)))
    return pd.DataFrame(rows), len(shared) // models


def main(out):
    holdout, calibration = load(out)
    table = intervals(holdout, calibration)
    table.to_csv(out / 'interval_forecasts.csv', index=False)
    summary = metrics(table)
    summary.to_csv(out / 'interval_metrics.csv', index=False)
    point, n = common(holdout)
    point.to_csv(out / 'common_metrics.csv', index=False)
    print(f'{holdout.model.nunique()} models, {n} common bank-origins')
    print(summary[summary.origin == 'all'][['model', 'variant', 'coverage', 'coverage_band_low',
                                            'coverage_band_high', 'width_bp']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', type=Path)
    main(parser.parse_args().results)
