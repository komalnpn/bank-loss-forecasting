"""Create aligned quarterly macro covariates from native FRED observations."""
import io
from pathlib import Path
import pandas as pd

SERIES = {'UNRATE':'unemployment','A191RL1Q225SBEA':'gdp_growth'}


def quarterly(payloads):
    columns = {}
    for code, name in SERIES.items():
        series = pd.read_csv(io.BytesIO(payloads[code]), index_col=0, parse_dates=True, na_values='.')[code]
        if series.index.has_duplicates:
            raise ValueError(f'Duplicate date in {code}')
        groups = series.groupby(series.index.to_period('Q'))
        required = 3 if code == 'UNRATE' else 1
        columns[name] = groups.mean().where(groups.count() == required)
        if code == 'UNRATE':
            # October 2025 is missing in the source. Use the two published months.
            exception = pd.Period('2025Q4')
            if groups.count().get(exception) == 2 and pd.isna(series.get('2025-10-01')):
                columns[name].loc[exception] = groups.mean().loc[exception]
            columns['unemployment_months'] = groups.count()
    return pd.DataFrame(columns).rename_axis('quarter').dropna()


if __name__ == '__main__':
    folder = Path('inputs/fred')
    quarterly({code:(folder/f'{code}.csv').read_bytes() for code in SERIES}).to_csv(folder/'macro.csv')
