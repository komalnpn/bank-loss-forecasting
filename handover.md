# Bank loan loss forecasting — research and engineering handover

**Verified December 3, 2026.** The project has a working local Git repository, a tested three-model pipeline, 97 completed quarters of real FDIC data, a synthetic end-to-end report and an independent two-quarter filing comparison. The full 2026Q3 empirical run is unfinished. There is no verified ranking on real banks. Start with the inventory below before deciding whether to download anything.

## 1. Repository identity and recovery

| Item | Verified detail |
|---|---|
| Repository | bank-loss-forecasting |
| Local root | /Users/komal.npn/Documents/Codex/2026-11-29/new-chat/bank-loss-forecasting |
| Branch | main |
| Original commit | bc2da1480d9f165c53c5b147091551cc2b7193f2 |
| Configured remotes at handover | None. No hosted repository URL is established by this checkout. |
| Versioned materials | Source, tests, environment requirements, Slurm template, FRED source and derived tables, Fed scenario inputs and project documentation |
| Local research materials | Raw and parsed FDIC data, archived comparisons, demo data and outputs under ignored directories |
| Companion guide | [agent.md](agent.md) contains the model contract, units, split definitions, file responsibilities and maintenance rules |

Identify the exact documentation checkpoint with the commands below. The commit hash is also supplied with delivery. The earlier bank-loss-forecasting.bundle represents the initial commit. The earlier setup ZIP predates the reconciliation program and these documents. Use the handover bundle for the versioned project at this checkpoint.

~~~sh
git rev-parse --show-toplevel
git branch --show-current
git remote -v
git log -2 --oneline
git status --short --branch
~~~

To restore from the handover bundle in a new parent directory, run the following. The clone's origin will point to the local bundle. That path represents a local archive. A hosted Git remote has to be configured separately. A clone retrieves versioned files only. To resume the existing download on another machine, copy data/fdic-quarters as well.

~~~sh
git clone -b main /path/to/bank-loss-forecasting-handover.bundle bank-loss-forecasting
cd bank-loss-forecasting
git log -1 --oneline
~~~

## 2. What was built and why

The research question concerns how models translate a specified macroeconomic path into bank losses over the following year. The project uses realized unemployment and GDP paths in a historical backtest. This gives all macro-sensitive models the same future information. A separate stress exercise feeds them the published Fed baseline and severely adverse paths. Historical accuracy and scenario sensitivity answer different questions.

The first implementation added the panel target, fit/calibration/holdout splits, historical bank mean, pooled OLS, histogram gradient boosting, interval calibration and scenario scoring. The later runner added a restartable quarter cache and an HTML report. The filing comparison then tested the values used in the target against an independent archive. The handover checkpoint collects those previously uncommitted changes alongside the instructions.

The current snapshot builds forecasts for the next four quarters using the origin’s loans as denominator. A one-quarter prediction, a rolling average loan denominator or an annualized quarterly ratio would measure something different. If the target changes, record the definition and rerun every comparator.

## 3. Real data on disk

On December 3 the 97 named quarter directories between 2001Q1 and 2025Q1 were contiguous. Reading all parsed banks.csv files yielded the following counts.

| Check | Result |
|---|---:|
| Bank-quarter observations | 688,668 |
| Distinct certificates across the entire history | 11,232 |
| Duplicate certificate-quarter keys | 0 |
| Missing loan balances | 0 |
| Missing year-to-date net charge-off amounts | 1,725 |
| Additional quarters needed for the planned end date | 6 |

The missing quarters are 2025Q2, 2025Q3, 2025Q4, 2026Q1, 2026Q2 and 2026Q3. Five temporary staging directories existed at inspection. They do not count as completed quarters. Missing charge-off amounts must remain missing during differencing. The total number of certificates spans entries and exits over time and does not represent banks active in one quarter.

The currently cached bank data could support historical labels through 2025Q1 and hence forecast origins through 2024Q1, subject to each bank’s eligibility. A complete panel through 2026Q3 would extend the last possible forecast origin to 2025Q3. The stress run uses 2025Q4 origin predictors, so it too needs additional bank data. The FRED snapshot already extends through 2026Q3.

The quarterly raw JSON and hashes record the FDIC vintage used in the original requests. Counts above were verified from parsed files. A full rehash of every raw page and a raw-to-parsed row audit remain independent checks for the final dataset.

## 4. Install and confirm the environment

Python 3.11 was used locally. The project accepts a range of NumPy, pandas and scikit-learn versions. Record the installed versions with any run used in a paper because the requirements file specifies ranges.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python project.py demo
~~~

All three unit tests passed again on December 3. They cover a known target and calendar alignment, the effect of a missing quarter, and the time separation between outcome windows across splits. The previously executed synthetic run produced 984 fit, 312 calibration and 576 holdout bank-origins. Its holdout contains 24 banks over 24 forecast origins from 2019Q4 to 2025Q3. Use results/synthetic/index.html to view the demonstration. Its output files are forecasts.csv, metrics.csv, coverage_by_origin.csv and fed_scenario.csv. Artificial performance numbers have no evidentiary value for the empirical comparison.

## 5. Resume the intended empirical run

Use the repository containing the saved cache. Start one runner. The command below requests six additional quarters if the inventory above is still current.

~~~sh
python project.py empirical --end 2026Q3
~~~

The runner reads the completed directories, downloads missing quarters, concatenates parsed records and copies the committed quarterly macro table into data/empirical-through-2026Q3. It then fits the models and writes tables and index.html under results/empirical-through-2026Q3. The underlying fetcher stages each download before renaming it. An interrupted page request can require replaying the current quarter. Completed quarters are reusable.

During the November session two processes attempted to publish the same quarter and one received a directory rename error. A subsequent workspace disconnect interrupted verification. For this checkpoint the evidence on disk resolves the latest complete quarter to 2025Q1. Run with one writer, confirm the requested end quarter, and check the final process exit. If the full end date remains inaccessible, an explicitly labelled preliminary run can use the cached end date:

~~~sh
python project.py empirical --end 2025Q1
~~~

That command is an available fallback. No such empirical output was present at the December 3 inventory. A shorter run has different holdout coverage and cannot produce the 2025Q4 Fed scenario. Record those limitations wherever preliminary scores appear.

## 6. Filing reconciliation and the denominator issue

The independent inputs are Chicago Fed archived Call Report files for March and June 2010. reconcile.py reads each SAS XPORT archive, joins the filing certificate RSSD9050 to the FDIC certificate, and compares consolidated loans RCFD2122 (domestic fallback RCON2122) with LNLSGR. It compares RIAD4635 less RIAD4605 with NTLNLS. It also compares quarterly flows, using Q1 directly and the Q2–Q1 difference for June. Values are in thousands of dollars.

~~~sh
python reconcile.py /path/to/call1003.zip /path/to/call1006.zip
~~~

The matched output at results/reconciliation/filing_matches.csv contains 7,261 March rows and 7,163 June rows. Comparisons below use paired, nonmissing values.

| Quantity | Exact | Comparable | Different |
|---|---:|---:|---:|
| Loan balance | 13,287 | 14,424 | 1,137 |
| Year-to-date net charge-offs | 14,398 | 14,402 | 4 |
| Quarterly net charge-offs | 14,389 | 14,397 | 8 |

Signed loan differences range from −83,979 to +115,241 in thousands of dollars. Certificates 25330, 3036 and 58991 provide starting points for the largest absolute discrepancies. Most charge-off values matched exactly, while the denominator requires investigation. A difference could arise from field construction, form coverage, data amendments or archive vintage. None of those explanations is established by the counts alone.

For the next reconciliation pass:

1. Take large positive and negative differences, near-zero differences, and exact matches. Retain the certificate and quarter for each example.
2. Resolve the FDIC field definition applicable in that quarter. Record the applicable Call Report line, reporting form and consolidated/domestic basis.
3. Compare the raw FDIC page to its parsed row. Inspect the matching filing schedules, including possible adjustments. Test each proposed explanation against multiple examples.
4. Quantify the remaining differences in dollars and as a share of loans. Check whether a small set of large banks dominates dollar-weighted metrics.
5. Extend spot checks into the holdout era before claiming that the historical reconciliation applies to modern filings. If a mapping changes, version it and rerun all affected targets.

[Chicago Fed complete files for 2001–2010](https://www.chicagofed.org/banking/financial-institution-reports/commercial-bank-data-complete-2001-2010) · [FDIC BankFind API documentation](https://api.fdic.gov/banks/docs/)

## 7. Verify and interpret the empirical outputs

First check the number of rows, certificates and mature targets by origin. For each scored bank-origin, verify that each of the three models produced one prediction against the same actual. Recompute one target from its four raw flows and origin loans. Check that the latest four origins with incomplete future outcomes do not appear as scored holdout rows. Review merger and exit attrition before generalizing findings to the banking population.

Then compare overall and per-origin MAE, RMSE, origin-loan-weighted MAE, mean absolute dollar error and achieved coverage. The first three rate metrics use basis points. Compare a model against the historical mean and OLS on the same observations. An overall improvement can coexist with worse shock-period errors or poor calibration. Distinguish that outcome explicitly.

Pair the Fed scenario forecasts by certificate, origin and model. The historical mean should give the same prediction in both scenarios. For OLS and boosting, summarize the distribution of adverse-minus-baseline changes in basis points and dollars. Inspect the banks carrying the largest dollar changes. The exercise has no observed severely adverse outcome for computing predictive accuracy.

## 8. Remaining research plan

| Order | Work | Evidence that closes it |
|---|---|---|
| 1 | Finish the FDIC snapshot | 103 named quarters through 2026Q3, unique bank-quarter keys, recorded missingness and recoverable sources |
| 2 | Resolve or quantify the denominator differences | Documented field mapping, worked examples and impact on the scored population |
| 3 | Run the empirical comparison | Complete forecasts and interval bounds, metrics, per-origin coverage, scenario pairs and dated run record |
| 4 | Add the pretrained comparator | Record checkpoint and revision, covariate handling, context length, forecast construction, training-data overlap risks, common scoring sample and calibration method |
| 5 | Evaluate flood exposure if the core comparison is complete | County exposure with timing and provenance, lagged branch-deposit weights, geographic coverage, and matched-sample incremental value |

Chronos-2 has not been implemented in this checkout. Begin with frozen inference and establish the bridge between its time-series outputs and the same four-quarter loss rate. Compare on identical bank-origins and specify how missing history or covariates affect eligibility. Any pretraining overlap with the historical holdout changes the interpretation of the comparison.

The proposed flood extension combines FEMA disaster declarations and NFIP claims with prior available FDIC Summary of Deposits weights. Branch geography is a proxy for lending exposure. Assess coverage and timing before adding the feature. Compare with and without the feature on the same sample.

## 9. Record to leave after each substantive run

Append a dated entry with the question tested, Git revision, exact command, input vintage and quarter range. Record trained model names, fit/calibration/holdout counts, last mature origin, principal metric table, artifact locations, discrepancies and next action. For a failed run, include the last complete quarter and whether a published snapshot exists. Preserve enough provenance to distinguish a source revision, code change and sample change when comparing later runs.

**December 3 checkpoint.** Inspected the repository, tracked and pending source files, branch and remotes, completed bank-quarter cache, reconciliation table and synthetic outputs. Reran the three unit tests. Established the six outstanding quarters and the size of the loan-balance discrepancies. This checkpoint is a documentation and recovery milestone. Empirical model fitting, a hosted remote, Chronos-2 and flood exposure remain open.
