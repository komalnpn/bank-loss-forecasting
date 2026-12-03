"""Compare the 2010Q1 and Q2 FDIC snapshots with archived Call Report schedules."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parent


def compare(archive, quarter):
    columns = ['RSSD9050', 'RSSD9017', 'RIAD4635', 'RIAD4605', 'RCFD2122', 'RCON2122']
    with ZipFile(archive) as z, z.open(next(n for n in z.namelist() if n.lower().endswith('.xpt'))) as f:
        chunks = pd.read_sas(f, format='xport', chunksize=256, encoding='latin1')
        filing = pd.concat([chunk[columns] for chunk in chunks], ignore_index=True)
    filing = filing.rename(columns={'RSSD9050': 'bank', 'RSSD9017': 'name'})
    filing = filing[filing.bank >= 1].copy()
    filing['bank'] = filing.bank.astype(int)
    filing['filing_nco_ytd'] = (filing.RIAD4635 - filing.RIAD4605).round()
    filing['filing_loans'] = filing.RCFD2122.fillna(filing.RCON2122).round()
    fdic = pd.read_csv(ROOT / 'data/fdic-quarters' / quarter / 'banks.csv')
    matched = fdic.merge(filing, on='bank', validate='one_to_one')
    matched['loan_difference'] = matched.loans - matched.filing_loans
    matched['nco_difference'] = matched.nco_ytd - matched.filing_nco_ytd
    return matched


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('march', type=Path)
    parser.add_argument('june', type=Path)
    args = parser.parse_args()
    checks = pd.concat([compare(args.march, '2010Q1'), compare(args.june, '2010Q2')])
    checks = checks.sort_values(['bank', 'quarter'])
    q1 = checks.quarter == '2010Q1'
    for name in ['nco_ytd', 'filing_nco_ytd']:
        prev = checks.groupby('bank')[name].shift()
        checks[name + '_quarterly'] = checks[name] - prev.where(~q1, 0)
    checks['flow_difference'] = checks.nco_ytd_quarterly - checks.filing_nco_ytd_quarterly
    out = ROOT / 'results/reconciliation'
    out.mkdir(parents=True, exist_ok=True)
    checks.to_csv(out / 'filing_matches.csv', index=False)
    for name in ['loan_difference', 'nco_difference', 'flow_difference']:
        d = checks[name].dropna()
        print(name, 'exact matches:', d.eq(0).sum(), 'of', len(d), 'comparable observations')
