# Agent guide for bank-loss-forecasting

Read this file when starting work on the project. Use [handover.md](handover.md) for the last verified inventory, open questions and restart sequence. [README.md](README.md) is the shorter operator guide. Commands below assume the repository root and a Python environment with the packages in requirements.txt.

## Research question and scope

Does a more flexible model improve a bank’s four-quarter cumulative net charge-off forecast when every model sees the same realized path for unemployment and GDP growth? The unit is an FDIC-insured institution at a quarter end. A forecast for 2019Q4 covers losses during calendar 2020. Evaluation is retrospective and conditional. A deployable real-time forecast would additionally need macro forecasts, release timestamps and historical vintages.

The current comparison consists of a historical bank mean, pooled linear regression and histogram gradient boosting. A pretrained time-series comparator is part of the research plan. A county-level flood exposure analysis is an extension after the core comparison. Keep these distinctions visible in abstracts, output tables and progress reports.

## Repository map and entry points

| Path | Responsibility | When to use it |
|---|---|---|
| project.py | Coordinates demo generation, cached FDIC downloads, backtesting and HTML reporting | Default entry point for a full run |
| fetch.py | Requests selected FDIC fields with pagination, validates record keys, archives responses, hashes source files and publishes snapshots | Inspect when a quarter fails or source definitions change |
| macro.py | Converts native FRED observations to a quarterly table | Rebuild after an intentional input update |
| inputs/fred/ | Native unemployment and real GDP growth data plus the derived panel | Committed macro vintage used by the runner |
| backtest.py | Constructs targets and features, assigns splits, fits models, calibrates intervals, scores outcomes and applies Fed scenarios | Reference implementation of the estimand and evaluation |
| demo.py | Generates a deterministic artificial population and macro history | Offline smoke test |
| scenarios/fed_2026.csv | Four quarters for each Fed scenario | Fixed-path sensitivity analysis |
| reconcile.py | Matches two archived Call Report cross-sections against FDIC values | Diagnose measurement differences |
| specs/comparison.json | Records the three models as first scored on the holdout and the prespecified Chronos-2 and interval-variant settings | Read before changing any model, interval or split setting |
| chronos_model.py | Chronos-2 zero-shot comparator on the same bank-origins, with split-conformal intervals and the Fed scenario | After backtest.py, with a pinned --revision; GPU recommended |
| intervals.py | Normalized, size-group (Mondrian) and lag-aware adaptive conformal intervals for every model, plus common-sample point metrics | After backtest.py and, if available, chronos_model.py |
| hpc/chronos.sbatch | GPU template for chronos_model.py followed by intervals.py | Set account, partition and GPU syntax first |
| tests/test_panel.py | Checks target arithmetic, quarter alignment, missing quarters and split boundaries | Run after modifying the panel or splitting logic |
| hpc/backtest.sbatch | Submits the backtest for an already assembled snapshot | CPU run on a configured Slurm cluster |
| data/ and results/ | Download cache, assembled inputs, model outputs and filing comparisons | Local artifacts excluded from version control |

## Data contract

A bank input row has bank, quarter, loans and nco_ytd. The bank key is the FDIC certificate. The quarter is a calendar period such as 2020Q1. FDIC CERT, REPDTE, LNLSGR and NTLNLS supply these four inputs. Monetary amounts in this pipeline are thousands of dollars. Preserve original values, including reported zeros and net recoveries. Missing flows have a different meaning from zero flows.

The macro table uses quarter as its key. unemployment is the mean of monthly unemployment rates in percentage points. gdp_growth is the quarterly real GDP growth series at its published annualized rate. unemployment_months records how many monthly observations support each average. The implementation makes a specific October 2025 exception, using the other two observed months in 2025Q4. Do not carry this exception forward to other incomplete quarters without documenting the reason.

Each FDIC cache directory represents one successfully published quarter. Its raw JSON, manifest and parsed banks.csv belong together. A manifest identifies the request and the SHA-256 of the saved response. The final assembled snapshot contains banks.csv and macro.csv. If archiving an empirical run, also preserve the underlying quarterly manifests and raw files or record where a verified copy can be recovered. Revised source data can change a later download.

## Target, predictors and eligibility

1. Sort within certificate by calendar quarter. Reject duplicate certificate-quarter pairs.
2. Convert year-to-date net charge-offs to a quarterly flow. Use the reported value directly in Q1. In Q2 through Q4 subtract the previous calendar quarter’s year-to-date value for that certificate. A gap makes the difference unavailable.
3. For origin t, add the flows at t+1 through t+4. Divide by loans at t. Keep the result as a fraction in model code. A target of 0.0025 is 25 basis points of origin loans.
4. Build trailing_rate from the four flows ending at t, divided by the same origin balance. Use log_loans and the eight future macro-path values as the other regression and boosting inputs.
5. Exclude a row from estimation or scoring when required model inputs or the outcome are missing. Nonpositive loans cannot support the denominator. Construct the Fed scenario from available origin features even if the four-quarter realized outcome is immature.

For example, if December year-to-date losses are 140, March losses are 12 and June year-to-date losses are 31, the first two flows of the new year are 12 and 19. A bank that disappears in June has no June flow to substitute. Always index by calendar quarter when moving observations forward or backward.

## Time splits and model contract

| Stage | Eligibility | Use |
|---|---|---|
| Fit | Last outcome quarter at or before 2015Q4 | Fit parameters, bank-specific means and pooled fallback |
| Calibration | Origin at or after 2015Q4 and last outcome at or before 2019Q4 | Estimate an interval radius per model from absolute residuals |
| Holdout | Origin at or after 2019Q4 and four complete future outcomes and macro observations | Compare predictions against observed outcomes |
| Published stress scenario | Bank predictors at 2025Q4, supplied paths for 2026Q1–Q4 | Compare each model across baseline and severely adverse scenarios |

A split boundary can be both the last outcome quarter of an earlier split and the forecast origin of the next. The next split’s outcomes begin the following quarter. Adjacent four-quarter targets within each split still overlap. Track that dependence when quantifying uncertainty. Banks in the same quarter also share the macro path.

The historical benchmark predicts the training mean for each previously observed bank and the pooled training mean for unseen banks. The linear and boosting models use a common feature matrix. Boosting currently uses 100 iterations, 15 maximum leaf nodes, fixed random state 24 and no early stopping. Models are frozen through the evaluation period. Changing hyperparameters after inspecting the holdout changes the interpretation of the comparison.

For 90% split-conformal intervals, use the calibration absolute residual at rank ceil(0.9 × (n+1)), counted from one. The code uses infinite radius if that rank exceeds n. Record observed coverage, especially in shock quarters. Correlation, distribution shift and overlapping horizons limit conclusions about future coverage.

## Output interpretation

| Output | Reading it correctly |
|---|---|
| forecasts.csv | One row per bank, forecast origin and model. Prediction, actual and bounds are fractions of origin loans. |
| metrics.csv | The all row pools bank-origins for each model. Other rows are per-origin. MAE and RMSE are in basis points. Loan-weighted MAE weights absolute rate error by origin loans. Mean absolute dollar error converts thousands to dollars. |
| coverage_by_origin.csv | Reports, mature targets and scored banks by quarter. A zero scored count can reflect split eligibility or incomplete features as well as immature labels. |
| fed_scenario.csv | Pair by bank and model at the same origin. Scenario sensitivity equals adverse prediction minus baseline prediction. Multiply by origin loans and 1,000 for implied dollars. |
| index.html | Summary generated by project.py with relative links to adjacent tables. Keep the report and tables together. |
| filing_matches.csv | Matched historical bank-quarters with archival and FDIC values and signed differences. Missing differences have no comparable pair. |

Use a fresh output directory when comparing alternative configurations. backtest.py writes individual CSVs and can leave files from an earlier or interrupted run in an existing directory. Confirm row counts, unique keys, expected model names and successful process exit before reporting scores.

## Safe restart and troubleshooting

- Run one empirical orchestrator against a cache at a time. Two writers publishing the same completed quarter caused a directory rename collision during the November run. Existing completed quarters can be reused.
- A tmp-prefixed staging directory is evidence of interrupted work. The runner looks for the named quarter directory. Inspect a temporary directory before deciding whether to retain it for diagnosis.
- If a source reports zero rows for the newest quarter, verify the published date. Record any revised end date and the implied last eligible origin.
- If a named snapshot exists, project.py reuses it. For a new vintage use another checkout or retain and clearly distinguish both snapshots. Keep data revision and model revision identifiable.
- Reconcile discrepancies before interpreting dollar-weighted errors. Rank differences by dollar size and fraction of reported balance. Inspect the reporting form, line, consolidation basis, file vintage and possible amendments for selected banks.
- The Slurm script expects an existing .venv, an assembled input directory and the repository as its submission directory. Site-specific accounts, partitions and environment activation need verification on the target cluster.

## Frozen settings and the added comparators

specs/comparison.json is the record of what is fixed. The three original models were first scored on the real holdout on December 3, 2026, so their settings are recorded as run, and changing them is a post-holdout change. The Chronos-2 and interval-variant settings were frozen before any holdout scoring of those methods.

chronos_model.py forecasts each bank's quarterly net charge-off rate (flow over previous-quarter loans, in basis points) four quarters ahead with unemployment and GDP growth as past and known-future covariates. The prediction is the sum of the four median forecasts, which assumes loans stay at the origin balance. It scores exactly the rows backtest.samples selects. It refuses to run without --revision so the checkpoint is pinned. Its outputs are chronos2_forecasts.csv, chronos2_calibration.csv, chronos2_fed_scenario.csv and chronos2_run.json.

intervals.py needs calibration_forecasts.csv, which backtest.py now writes. Results from runs before this change need a rerun of backtest.py; the point forecasts and split intervals are unchanged. The adaptive variant updates only from outcomes that have matured four quarters later; it ignores the extra filing delay of about two months.

## Maintaining this file

Update this guide whenever the field mapping, units, target, split dates, scoring population, entry points, model list or output layout changes. Update the dated evidence in handover.md after a material run. Record the command, code revision, input vintage, output paths, validation results and any unresolved issue. Link the guide from the README and keep paths relative so a cloned or bundled checkout remains navigable. An experiment is complete when its artifacts, checks and interpretation can all be reproduced from the recorded inputs.
