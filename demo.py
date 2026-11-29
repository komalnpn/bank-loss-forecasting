"""Generate deterministic artificial observations to exercise the workflow."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate(out):
    rng = np.random.default_rng(24)
    quarters = pd.period_range('2004Q1','2026Q3',freq='Q')
    t = np.arange(len(quarters))
    shock = np.exp(-((t-22)/6)**2) + 1.7*np.exp(-((t-65)/3)**2)
    u = 5 + 0.7*np.sin(t/7) + 3*shock
    growth = 2 + rng.normal(0,1,len(t)) - 4*shock
    macro = pd.DataFrame(dict(quarter=quarters, unemployment=u, gdp_growth=growth))
    rows = []
    for bank in range(24):
        loans = np.exp(rng.normal(12,1.5)) * np.exp(.007*t)
        losses = loans*(.0005 + .00004*bank + .0009*shock + rng.normal(0,.00035,len(t)))
        flow = pd.Series(losses).groupby(quarters.year).cumsum()
        rows.append(pd.DataFrame(dict(quarter=quarters, bank=bank, loans=loans, nco_ytd=flow)))
    out.mkdir(parents=True,exist_ok=True)
    pd.concat(rows).to_csv(out/'banks.csv',index=False)
    macro.to_csv(out/'macro.csv',index=False)


if __name__ == '__main__':
    generate(Path('data/synthetic'))
