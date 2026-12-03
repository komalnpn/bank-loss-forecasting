# Bank loan loss forecasting

Compare bank-level forecasts of cumulative four-quarter net charge-offs under a supplied macroeconomic path. The initial implementation has a historical bank-mean benchmark, pooled dynamic OLS, histogram gradient boosting, split-conformal intervals and a separate Federal Reserve scenario run. The committed economic data are real. The smoke test uses artificial bank and macro data.

## Project documentation

[Agent guide](agent.md) · [Research and engineering handover](handover.md)

## Start here

Open `results/synthetic/index.html` in the project ZIP for the executed demonstration.
It includes forecast errors, interval coverage and links to all four output tables.

After installing the requirements below, run `python project.py demo` to rebuild the demonstration.
Run `python project.py empirical --end 2026Q3` from an environment with access to api.fdic.gov to fetch
the historical bank panel and produce the same report on real data. The included FRED snapshot ends
in 2026Q3. Each completed FDIC quarter is saved with its raw pages and hashes under
`data/fdic-quarters`. Rerunning picks up at the first missing quarter. To collect a fresh vintage,
use a fresh project directory. If the last requested quarter has no records, use the last published quarter.

The empirical report is written to `results/empirical-through-2026Q3/index.html` for that end date.
Before using empirical results, reconcile selected bank-quarters against RI-B charge-offs less recoveries
and the matching loan balance on RC-C. Include a first quarter to check the annual reset and a later quarter
to check the year-to-date difference. Record the certificate, date, filing amounts, FDIC amounts and differences.
Chronos-2 and the flood exposure extension are planned.

## Run locally

From the repository root, use Python 3.11 and run:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python demo.py
python backtest.py data/synthetic results/synthetic
```

For the empirical run, download a new FDIC snapshot and use the included FRED panel:

```sh
python fetch.py data/empirical --macro-csv inputs/fred/macro.csv
python backtest.py data/empirical results/empirical
```

Omit the macro argument to refresh both sources. The downloader starts in 2001Q1, queries all reporting banks by quarter and saves raw responses with retrieval time and SHA-256 hashes. It publishes a snapshot only after the download completes. Use a new directory for each vintage. To shorten a connectivity check, pass matching --start and --end quarters. Such a check is too short to fit the models.

## Data and estimand

* FDIC BankFind financials, one row per insurance certificate and report quarter. NTLNLS is cumulative calendar-year net charge-offs. The pipeline differences within a year and uses the reported first-quarter amount directly. LNLSGR is the origin gross loan and lease balance. Both amounts are in thousands of dollars. Confirm the mapping and reconcile a sample against RI-B and RC-C before interpreting results. [FDIC API documentation](https://api.fdic.gov/banks/docs/)
* Each target is the sum of four consecutive future quarterly net charge-offs divided by loans at the forecast origin. Rates are fractions and can be negative. Origin balances make implied dollar forecasts directly comparable across models. Missing flows, gaps and nonpositive origin balances exclude that target. All-bank retrieval includes historical charters. Exits and mergers can still affect the scored sample. Inspect coverage_by_origin.csv before drawing population-level conclusions.
* The two FRED native-frequency tables are included from January 2001, retrieved November 29, 2026. The macro panel has 103 quarters ending 2026Q3. GDP is already annualized quarterly growth. Unemployment is a quarterly mean. October 2025 is missing in the source, so 2025Q4 uses two published months. The observation count is included. The uncompleted 2026Q4 unemployment quarter is excluded. Run python macro.py to rebuild the panel. These are revised data. [Unemployment](https://fred.stlouisfed.org/data/UNRATE) · [Real GDP growth](https://fred.stlouisfed.org/data/A191RL1Q225SBEA)
* The macro-sensitive models use all four supplied quarterly values for both series, trailing four-quarter losses over current loans, and log origin loans. The historical bank mean uses a pooled training mean for unseen banks. Bank predictors stop at the origin. Report quarter labels abstract from filing delays.

## Evaluation

Fit labels mature by 2015Q4. Calibration origins start at 2015Q4 and calibration labels mature by 2019Q4. The first evaluation origin is 2019Q4, forecasting losses from 2020Q1 through 2020Q4. Later evaluation origins require all four outcomes and all four quarters of macro data. No outcome quarter is shared across fit, calibration and evaluation. Models are frozen after fitting. Within each split, neighboring origins overlap.

forecasts.csv contains predictions, actuals and bounds. metrics.csv reports overall and origin-specific MAE, RMSE and origin-loan-weighted MAE in basis points, mean absolute dollar error, and empirical coverage of nominal 90% intervals. Each model uses a pooled finite-sample calibration quantile of absolute errors. Correlated banks, overlapping horizons and shocks limit exchangeability. Inspect the origin-level coverage in shock years. This is a conditional backtest with realized future macro data.

fed_scenario.csv uses 2025Q4 bank inputs and each of the Fed's published 2026Q1–Q4 baseline and severely adverse paths for real GDP growth and unemployment. It can score banks with no mature 2026 loss label. Match predictions by bank and model and compare the change in rates and implied dollars. The historical bank mean should have zero change. Inspect the direction and dispersion of OLS and boosting responses, particularly where macro inputs exceed training support. [Federal Reserve final 2026 scenarios, Tables 3.A and 4.A](https://www.federalreserve.gov/publications/2026-stress-test-scenarios.htm)

## Compute and next experiments

The first three models run on CPU. On a Slurm cluster, copy the checkout and data, create the environment there, and submit from the repository root:

```sh
sbatch hpc/backtest.sbatch data/empirical results/empirical
```

The submission is a portable template. Set account and partition according to the cluster. No cluster credentials are needed for local work.

Next milestone: validate FDIC reporting units, field history, merger effects, and panel attrition on real filings. Then add a frozen Chronos-2 comparator using past bank losses and known future macro covariates, aligned to the same bank-origins, denominator, and calibration split. Record checkpoint revision, pretraining dates and possible overlap with evaluation data. Treat its historical evaluation as retrospective. Try zero-shot inference before allocating a GPU for fine-tuning. [Chronos-2 model card](https://huggingface.co/amazon/chronos-2)

Chronos-2 and alternative intervals are drafted. Install `requirements-chronos.txt`, then run `python chronos_model.py <snapshot> <results> --revision <sha> --device cuda` and `python intervals.py <results>`, or submit `hpc/chronos.sbatch`. Settings are fixed in `specs/comparison.json`.

After the core comparison, test lagged county-level FEMA declarations and NFIP claims using prior available FDIC Summary of Deposits branch-deposit weights. Compare matched bank-origins with and without exposure for OLS and boosting. Branch presence proxies for lending geography. Claims also reflect insurance take-up and reporting delays. Test alternative weighting and geographic coverage.
