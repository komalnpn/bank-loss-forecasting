"""Fetch public inputs into a new, self-contained, dated snapshot."""
import argparse
import hashlib
import json
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd
from macro import SERIES, quarterly


def fetch(url, raw, name, manifest):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response:
                payload = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    (raw / name).write_bytes(payload)
    manifest.append(dict(url=url, file=name, sha256=hashlib.sha256(payload).hexdigest()))
    return payload


def download(out, start, end, macro_csv=None):
    if out.exists():
        raise FileExistsError(f"Choose a new snapshot directory: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / 'snapshot'
        raw = stage / 'raw'
        raw.mkdir(parents=True)
        manifest, rows = [], []
        for quarter in pd.period_range(start, end, freq='Q'):
            date_key = quarter.end_time.strftime('%Y%m%d')
            offset = 0
            while True:
                query = urlencode(dict(filters=f'REPDTE:{date_key}', fields='CERT,REPDTE,NTLNLS,LNLSGR',
                                       sort_by='CERT', sort_order='ASC', limit=10000, offset=offset, format='json'))
                payload = fetch('https://api.fdic.gov/banks/financials?' + query, raw,
                                f'fdic-{date_key}-{offset}.json', manifest)
                page = json.loads(payload)
                records = [item['data'] for item in page['data']]
                total = int(page['meta']['total'])
                if total == 0:
                    raise ValueError(f'FDIC has no records for {quarter}. Check the last published quarter.')
                if not records and offset < total:
                    raise ValueError(f'Incomplete FDIC page for {quarter}')
                if any(str(row.get('REPDTE')) != date_key or row.get('CERT') is None for row in records):
                    raise ValueError(f'Unexpected FDIC reporting date or missing certificate for {quarter}')
                rows.extend(records)
                offset += len(records)
                if offset >= total:
                    break
        if not rows:
            raise ValueError(f'FDIC returned no banks for {start} through {end}. Check the reporting date.')
        banks = pd.DataFrame(rows)
        banks = banks.rename(columns={'CERT':'bank','NTLNLS':'nco_ytd','LNLSGR':'loans'})
        banks['quarter'] = pd.to_datetime(banks.REPDTE.astype(str), format='%Y%m%d').dt.to_period('Q')
        if banks.duplicated(['bank','quarter']).any():
            raise ValueError('Duplicate bank and quarter')
        banks[['bank','quarter','loans','nco_ytd']].to_csv(stage/'banks.csv', index=False)
        if macro_csv:
            payload = macro_csv.read_bytes()
            (stage/'macro.csv').write_bytes(payload)
            manifest.append(dict(file='macro.csv', source=str(macro_csv),
                                 sha256=hashlib.sha256(payload).hexdigest()))
        else:
            payloads = {}
            for code in SERIES:
                payloads[code] = fetch('https://fred.stlouisfed.org/graph/fredgraph.csv?id='+code, raw, code+'.csv', manifest)
            quarterly(payloads).to_csv(stage/'macro.csv')
        (stage/'manifest.json').write_text(json.dumps(dict(retrieved=datetime.now(timezone.utc).isoformat(),
                                                          inputs=manifest), indent=2))
        stage.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--start', default='2001Q1')
    parser.add_argument('--end', default=str(pd.Period(date.today(), freq='Q')-1))
    parser.add_argument('--macro-csv', type=Path, help='Reuse an existing quarterly FRED snapshot')
    args = parser.parse_args()
    download(args.out, args.start, args.end, args.macro_csv)
