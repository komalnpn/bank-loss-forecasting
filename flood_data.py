"""Download inputs for the flood-exposure extension into data/ (ignored by git).

data/sod/<year>.csv: FDIC Summary of Deposits branch rows (CERT, YEAR, STCNTYBR, DEPSUMBR), June 30 of each year.
data/fema/declarations.csv: OpenFEMA DisasterDeclarationsSummaries (v2), county-level rows.
Each completed file is written atomically and reused on later runs.
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-client'}), timeout=180) as r:
        return json.load(r)


def sod_year(year, out):
    path = out / f'{year}.csv'
    if path.exists():
        return
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode(dict(filters=f'YEAR:{year}', fields='ID,CERT,YEAR,STCNTYBR,DEPSUMBR',
                                        limit=10000, offset=offset, sort_by='UNINUMBR', sort_order='ASC', format='json'))
        page = fetch('https://api.fdic.gov/banks/sod?' + q)
        rows += [r['data'] for r in page['data']]
        offset += 10000
        if offset >= page['meta']['total']:
            break
    frame = pd.DataFrame(rows).drop_duplicates('ID')[['CERT', 'YEAR', 'STCNTYBR', 'DEPSUMBR']]
    if len(frame) != page['meta']['total']:
        raise ValueError(f'SOD {year}: {len(frame)} rows, expected {page["meta"]["total"]}')
    frame.to_csv(path.with_suffix('.tmp'), index=False)
    path.with_suffix('.tmp').rename(path)
    print(f'SOD {year}: {len(frame)} branches', flush=True)


def declarations(out):
    path = out / 'declarations.csv'
    if path.exists():
        return
    fields = 'disasterNumber,fipsStateCode,fipsCountyCode,incidentType,declarationType,declarationDate,incidentBeginDate,incidentEndDate'
    rows, skip = [], 0
    while True:
        q = urllib.parse.urlencode({'$select': fields, '$top': 10000, '$skip': skip, '$orderby': 'id',
                                    '$inlinecount': 'allpages'})
        page = fetch('https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries?' + q)
        batch = page['DisasterDeclarationsSummaries']
        rows += batch
        skip += 10000
        if not batch or skip >= page['metadata']['count']:
            break
    frame = pd.DataFrame(rows)
    frame.to_csv(path.with_suffix('.tmp'), index=False)
    path.with_suffix('.tmp').rename(path)
    print(f'FEMA declarations: {len(frame)} rows (reported {page["metadata"]["count"]})', flush=True)


if __name__ == '__main__':
    first, last = (int(x) for x in (sys.argv[1:3] or (2000, 2025)))
    (ROOT / 'data/fema').mkdir(parents=True, exist_ok=True)
    (ROOT / 'data/sod').mkdir(parents=True, exist_ok=True)
    declarations(ROOT / 'data/fema')
    for year in range(first, last + 1):
        sod_year(year, ROOT / 'data/sod')
