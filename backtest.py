"""Four-quarter, fixed-origin-denominator conditional loss backtest."""
import argparse
import warnings
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

MACRO = ['unemployment', 'gdp_growth']
PATH = [f'{name}_{h}' for h in range(1,5) for name in MACRO]
FEATURES = ['trailing_rate', 'log_loans', *PATH]


def panel(banks, macro):
    banks = banks.copy()
    banks['quarter'] = pd.PeriodIndex(banks.quarter, freq='Q')
    banks = banks.set_index(['bank','quarter'], verify_integrity=True).sort_index()
    macro = macro.copy()
    macro.index = pd.PeriodIndex(macro.index, freq='Q')
    if macro.index.has_duplicates:
        raise ValueError('Duplicate macro quarter')
    q = banks.index.get_level_values('quarter')
    ids = banks.index.get_level_values('bank')

    def at(series, displacement):
        keys = pd.MultiIndex.from_arrays([ids, q + displacement])
        return series.reindex(keys).to_numpy(dtype=float)

    flow = banks.nco_ytd - np.where(q.quarter == 1, 0, at(banks.nco_ytd,-1))
    loans = banks.loans.where(banks.loans > 0)
    banks['log_loans'] = np.log(loans)
    banks['trailing_rate'] = sum(at(flow,-h) for h in range(4)) / loans
    banks['actual'] = sum(at(flow,h) for h in range(1,5)) / loans
    # Interval scale known at the origin: dispersion of the last eight quarterly flows over origin loans.
    # Not a model feature; used only by the normalized conformal variant in intervals.py.
    past = np.column_stack([at(flow,-h) for h in range(8)]) / loans.to_numpy()[:,None]
    enough = np.sum(~np.isnan(past), axis=1) >= 4
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        banks['rate_volatility'] = np.where(enough, np.nanstd(past, axis=1, ddof=1), np.nan)
    for h in range(1,5):
        for name in MACRO:
            banks[f'{name}_{h}'] = macro[name].reindex(q+h).to_numpy()
    return banks.reset_index()


def samples(frame):
    usable = frame.dropna(subset=[*FEATURES,'actual'])
    end = usable.quarter + 4
    return (usable[end <= pd.Period('2015Q4')],
            usable[(usable.quarter >= pd.Period('2015Q4')) & (end <= pd.Period('2019Q4'))],
            usable[usable.quarter >= pd.Period('2019Q4')])


def split_radius(residuals, level=.90):
    """Split-conformal radius: absolute residual at rank ceil(level*(n+1)), infinite if that rank exceeds n."""
    errors = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    rank = math.ceil(level*(len(errors)+1))
    return errors[rank-1] if rank <= len(errors) else np.inf


def fit_models(train):
    bank_means = train.groupby('bank').actual.mean()
    fallback = train.actual.mean()
    predictions = {'bank_mean':lambda data: data.bank.map(bank_means).fillna(fallback).to_numpy()}
    for name, model in [('pooled_ols', LinearRegression()),
                        ('boosting', HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                                                  early_stopping=False, random_state=24))]:
        model.fit(train[FEATURES], train.actual)
        predictions[name] = lambda data, model=model: model.predict(data[FEATURES])
    return predictions


def score(group):
    errors = group.prediction - group.actual
    weights = group.loans
    return dict(rows=len(group), banks=group.bank.nunique(), mae_bp=10000*errors.abs().mean(),
                rmse_bp=10000*np.sqrt(np.mean(errors**2)),
                loan_weighted_mae_bp=10000*np.average(errors.abs(), weights=weights),
                mean_abs_dollar_error=1000*(weights*errors.abs()).mean(),
                coverage_90=((group.lower <= group.actual) & (group.actual <= group.upper)).mean())


def run(source, out):
    banks = pd.read_csv(source/'banks.csv')
    macro = pd.read_csv(source/'macro.csv', index_col='quarter')
    frame = panel(banks, macro)
    train, calibration, test = samples(frame)
    if min(map(len,(train,calibration,test))) == 0:
        raise ValueError('Insufficient complete quarters for fit, calibration, or holdout')
    out.mkdir(parents=True,exist_ok=True)
    models = fit_models(train)
    results, calibrated = [], []
    keep = ['bank','quarter','loans','actual','log_loans','rate_volatility']
    for name, predict in models.items():
        fitted = predict(calibration)
        radius = split_radius(fitted - calibration.actual)
        pred = predict(test)
        results.append(test[keep].assign(model=name, prediction=pred, lower=pred-radius, upper=pred+radius))
        calibrated.append(calibration[keep].assign(model=name, prediction=fitted))
    forecasts = pd.concat(results,ignore_index=True)
    forecasts.to_csv(out/'forecasts.csv',index=False)
    # Calibration-window predictions let intervals.py build alternative conformal intervals.
    pd.concat(calibrated,ignore_index=True).to_csv(out/'calibration_forecasts.csv',index=False)
    metrics = []
    for name, group in forecasts.groupby('model'):
        for origin, subset in [('all',group), *group.groupby('quarter')]:
            metrics.append(dict(model=name, origin=origin, **score(subset)))
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    counts = frame.groupby('quarter').agg(reports=('bank','size'), mature_targets=('actual','count'))
    counts['scored_banks'] = test.groupby('quarter').size().reindex(counts.index,fill_value=0)
    counts.to_csv(out/'coverage_by_origin.csv')
    scenario = pd.read_csv(Path(__file__).parent/'scenarios/fed_2026.csv')
    origin = pd.Period('2025Q4')
    base = frame[frame.quarter == origin].dropna(subset=FEATURES[:2])
    response = []
    for label, path in scenario.groupby('scenario'):
        fixed = base.copy()
        for h, row in enumerate(path.itertuples(),1):
            assert pd.Period(row.quarter) == origin+h
            for key in MACRO:
                fixed[f'{key}_{h}'] = getattr(row,key)
        if len(fixed):
            for model, predict in models.items():
                response.append(fixed[['bank','quarter','loans']].assign(
                    scenario=label,model=model,prediction=predict(fixed)))
    if response:
        pd.concat(response).to_csv(out/'fed_scenario.csv',index=False)
    print(f'Fit {len(train)}, calibration {len(calibration)}, holdout {len(test)} bank-origins; '
          f'holdout origins {test.quarter.min()} to {test.quarter.max()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.input,args.output)
