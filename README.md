# Forecasting U.S. Bank Loan Losses with Time-Series Foundation Models

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![Data: FDIC + FRED](https://img.shields.io/badge/data-FDIC%20%7C%20FRED%20%7C%20FEMA-lightgrey)

An end-to-end research pipeline that forecasts each U.S. bank's **four-quarter net charge-off rate** from public regulatory filings and compares zero-shot time-series foundation models (Chronos-2, TimesFM 3.0) with gradient boosting and econometric panel models.

The study covers **4,999 banks and 714,976 bank-quarters (2001Q1–2026Q3)** from FDIC Call Reports. It includes a rolling-origin backtest over 2008–2025, formal forecast-comparison tests, leakage checks for the pretrained models, conformal prediction intervals and Federal Reserve stress scenarios.

## Key findings

- **Persistence is a strong baseline.** At a one-year horizon, charge-offs are highly persistent. On the 2019–2025 holdout, "next year equals last year" ties Chronos-2 and median-loss boosting.
- **Foundation models win where it matters most for supervisors.** With only real-time macro information (no-change, VAR and Survey of Professional Forecasters paths), TimesFM 3.0 has the lowest loan-weighted error over 2008–2025: **27.0–27.7 bp** against 29.4–30.7 bp for Chronos-2 and 31.9–34.3 bp for boosting (Diebold–Mariano p ≤ 0.02).
- **The ranking depends on the loss function.** Most of Chronos-2's initial edge over boosting disappears once boosting is fit to the same median target with absolute-error loss.
- **Leakage checks pass.** Forecasts are unchanged when all dates are shifted by 120 years, and both foundation models still beat boosting on a synthetic panel they cannot have seen.
- **Intervals need conditional calibration.** Split-conformal 90% intervals reach 90–93% coverage overall but only 73–78% in the financial crisis and for the most volatile banks. A volatility-stratified (Mondrian) variant restores 89–94% coverage in every volatility group.
- **Flood exposure is not a driver of losses.** A well-powered two-way fixed-effects design rules out effects above about 1 bp.

## Results

### Aggregate forecasts on the 2019–2025 holdout

![Realized vs predicted four-quarter loss rates, loan-weighted and median bank](docs/figures/fig1_aggregate_forecasts.png)

Loan-weighted (left) and median-bank (right) loss rates at each forecast origin. Chronos-2 and gradient boosting track the realized path after the 2020 shock. Pooled OLS is badly biased for large banks.

### Individual banks

![Realized vs predicted loss rates for four example banks](docs/figures/fig2_example_banks.png)

Four banks across the size and volatility range, with the Chronos-2 90% interval shaded.

### Response to the Federal Reserve 2026 severely adverse scenario

![Extra four-quarter losses each model predicts under the Fed severely adverse path](docs/figures/fig3_scenario_response.png)

Extra losses each model predicts when unemployment rises to about 9% and GDP contracts. The foundation models respond weakly to the macro path, while boosting and OLS react strongly. This motivates a hybrid design that uses a foundation model for the level and a macro model for the stress response (`hybrid.py`).

## Methodology

| Component | Approach |
|---|---|
| **Target** | Sum of the next four quarterly net charge-offs divided by loans at the origin, in basis points |
| **Features** | Trailing four-quarter loss rate, log loans, and four quarters each of unemployment and real GDP growth |
| **Models** | Persistence, historical bank mean, pooled OLS, panel fixed-effects OLS and median regressions, histogram gradient boosting (squared and absolute-error loss), Chronos-2 and TimesFM 3.0 (zero-shot) |
| **Macro paths** | Realized, no-change, VAR(1) estimated on data up to the origin, and the Philadelphia Fed SPF |
| **Evaluation** | Fixed holdout (2019Q4–2025Q3, 109,387 common bank-origins) and expanding-window rolling origins (71 origins, 2008–2025) with no outcome quarter shared across fit, calibration and test |
| **Statistical tests** | Diebold–Mariano with HLN correction and Newey–West variance, model confidence set, Giacomini–Rossi fluctuation test, Murphy diagrams |
| **Uncertainty** | Split conformal, Mondrian conformal by size and volatility, normalized and adaptive conformal intervals |
| **Stress testing** | Federal Reserve 2026 baseline and severely adverse scenarios, with a Shapley split of the response into unemployment and GDP effects |

## Repository structure

```
├── project.py            # Entry point: demo, cached FDIC download, backtest and HTML report
├── fetch.py              # FDIC BankFind API client with pagination, hashing and resumable snapshots
├── macro.py              # Builds the quarterly macro panel from native FRED series
├── backtest.py           # Targets, features, splits, models, conformal intervals and Fed scenarios
├── significance.py       # Diebold–Mariano tests and model confidence set
├── stress_drivers.py     # Shapley decomposition of stress responses
├── hybrid.py             # Foundation-model level plus macro-model stress response
├── flood_data.py         # FDIC Summary of Deposits and OpenFEMA downloads
├── flood_feature.py      # Deposit-weighted county flood exposure per bank
├── flood_residuals.py    # Forecast residuals by realized flood exposure
├── reconcile.py          # Checks FDIC values against archived Call Report schedules
├── paper_tables.py       # Paper tables from a results directory
├── make_figures.py       # Figures shown above
├── demo.py               # Synthetic bank panel for an offline smoke test
├── inputs/fred/          # FRED unemployment and real GDP growth snapshot
├── scenarios/            # Federal Reserve 2026 scenario paths
├── hpc/                  # Slurm job template
├── tests/                # Unit tests for target construction and splits
└── docs/figures/         # Result figures
```

## Getting started

Requires Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests
```

**Synthetic demo (offline):**

```sh
python project.py demo
```

**Full empirical run** (needs access to `api.fdic.gov`; downloads are cached and resumable):

```sh
python project.py empirical --end 2026Q3
```

The report is written to `results/empirical-through-2026Q3/index.html`. To run on a Slurm cluster:

```sh
sbatch hpc/backtest.sbatch data/empirical results/empirical
```

## Data sources

- [FDIC BankFind Suite API](https://api.fdic.gov/banks/docs/): quarterly Call Report financials and Summary of Deposits
- [FRED](https://fred.stlouisfed.org/): civilian unemployment rate (UNRATE) and real GDP growth (A191RL1Q225SBEA)
- [Federal Reserve 2026 stress test scenarios](https://www.federalreserve.gov/publications/2026-stress-test-scenarios.htm)
- [OpenFEMA](https://www.fema.gov/about/openfema/data-sets): disaster declarations and NFIP claims
- [Chronos-2](https://huggingface.co/amazon/chronos-2) and [TimesFM](https://github.com/google-research/timesfm) pretrained models

## Limitations

Evaluation is retrospective. Under loan weighting there are only about 30 effective banks per origin. TimesFM's pretraining corpus is undisclosed, so leakage on real series cannot be fully ruled out. The foundation models are evaluated zero-shot.

## Author

**Komal Neupane** · [GitHub](https://github.com/komalnpn)
