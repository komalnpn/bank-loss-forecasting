# Bank loan loss forecasting — research and engineering handover

**Verified December 3, 2026.** The project has a working local Git repository, a tested three-model pipeline, 97 completed quarters of real FDIC data, a synthetic end-to-end report and an independent two-quarter filing comparison. The full 2026Q3 empirical run is unfinished. There is no verified ranking on real banks. Start with the inventory below before deciding whether to download anything.

## 1. Repository identity and recovery

| Item | Verified detail |
|---|---|
| Repository | bank-loss-forecasting |
| Local root | ~/Desktop/bank-loss-forecasting (moved from the original checkout on Dec 3, 2026) |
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

**December 3, 2026 — FDIC snapshot completed and first empirical run.** Repository now lives at ~/Desktop/bank-loss-forecasting (no remote, revision f8b4795, clean tree before the run). The five staging directories noted above were no longer present; the cache held exactly the 97 contiguous quarters 2001Q1–2025Q1 and the counts in §3 reproduced exactly. Unit tests passed (3/3) and `python project.py demo` reproduced byte-identical synthetic outputs, using the system Python 3.11 (numpy 2.0.2, pandas 2.2.2, scikit-learn 1.7.0; no .venv). The FDIC API reported 4,494 / 4,452 / 4,411 / 4,353 / 4,314 / 4,284 filers for 2025Q2–2026Q3. A single writer ran `python3.11 project.py empirical --end 2026Q3` (exit 0, about 25 s). Snapshot: 103 contiguous quarters, 714,976 bank-quarters, 11,249 certificates, 0 duplicate keys, 0 missing loans, 1,827 missing YTD charge-offs (17 certificates in each new quarter). Splits: fit 411,789, calibration 71,504, holdout 109,387 bank-origins over 4,999 banks, origins 2019Q4–2025Q3; every scored bank-origin has all three models against one actual; 2025Q4 onward have no mature targets. Fed scenario: 25,800 rows at origin 2025Q4. Pooled holdout scores (preliminary until the denominator reconciliation is done): MAE 47.5 / 35.0 / 23.0 bp, loan-weighted MAE 66.3 / 118.5 / 19.8 bp, 90% coverage 90.9 / 85.8 / 92.7% for bank mean / OLS / boosting. RMSE in the hundreds of bp points to heavy-tailed targets from small origin balances. Outputs: data/empirical-through-2026Q3, results/empirical-through-2026Q3. Next: rehash raw pages for the new quarters, then the denominator reconciliation and a tail/outlier review before interpreting scores.

**December 3, 2026 — output verification and tail review (local, branch specs-chronos-conformal c98aef9 backtest; predictions identical to the f8b4795 run).** 200 random scored targets recomputed from raw YTD flows matched to 1e-16. Boosting has the lowest MAE at all 24 holdout origins, after winsorizing actuals and predictions at the 0.5/99.5 percentiles (17.5 vs 30.2 OLS vs 36.0 bank mean bp), and in every loan-size quartile. Pooled OLS predicts negative four-quarter losses for 37.8% of scored bank-origins and 95.8% of the largest 1% by loans (e.g. cert 628 near −110 bp at every 2024–25 origin against +65–70 bp realized), so its loan-weighted MAE reflects a linear log_loans extrapolation rather than data error. OLS MAE jumps to 108 bp at origin 2020Q1 (realized 2020 unemployment path) and its 90% intervals cover 66–70% in 2019–2020. Fed scenario: OLS shifts every bank by the same 66.8 bp (no interactions), boosting median 41 bp (10–90%: 36–70 bp), bank mean 0 by construction. Script: results/empirical-through-2026Q3/review.py. Chronos-2 submitted on Jubail as bank-setup 19664997 → bank-chronos 19664998 (scripts in hpc/jubail/).

**December 3, 2026 — Chronos-2 zero-shot run (local CPU).** Jubail job bank-setup 19664997 failed (pip pulled transformers 5.x, incompatible with torch 2.5.1); its dependent bank-chronos 19664998 was cancelled. Chronos-2 turned out fast on CPU (500 bank-origins in 6 s), so the full run was done on the Mac: code = branch chronos-run (c7c2a42, which adds a skip for bank-origins with no rate history, plus Jubail scripts pinning torch 2.5.1 / transformers 4.51.3 / accelerate 1.3.0), model amazon/chronos-2 revision 29ec3766d36d6f73f0696f85560a422f50e8498c, Python 3.11, outputs and pip freeze in results/empirical-through-2026Q3-chronos (about 2 min of model time plus intervals.py). Skipped for no history: 1 calibration row, 0 holdout rows. Common sample 109,387 bank-origins: MAE 47.5 / 35.0 / 23.0 / **16.8** bp, RMSE 479 / 163 / 175 / 124, loan-weighted MAE 66.3 / 118.5 / **19.8** / 26.1, split coverage 90.9 / 85.8 / 92.7 / 90.8% for bank mean / OLS / boosting / Chronos-2. Chronos-2 has the lowest MAE at 21 of 24 origins but loses to boosting at 2019Q4–2020Q2 (the COVID unemployment shock) and on loan-weighted error; it wins in every size quartile and after winsorizing (13.6 vs 17.5 bp). Its Fed scenario response is weak (median adverse-minus-baseline 1.9 bp vs 41 bp boosting, 66.8 bp OLS) with a few extreme outliers (max 20,624 bp), so the zero-shot model reads mostly as a strong persistence forecaster that barely uses the macro covariates. Interval variants: see interval_metrics.csv (normalized intervals undercover for every model, 80–86%).

**December 3, 2026 — Fed scenario plausibility (2025Q4 origin, 4,300 banks).** Severely adverse raises unemployment from 4.6 to 9.0% and cuts GDP growth to −5.4%. Chronos-2 zero-shot: 70% of banks move by less than 5 bp, 12% get *lower* predicted losses under the adverse path, loan-weighted mean shift 14 bp; boosting 106 bp loan-weighted, OLS 66.8 bp for every bank. Spearman correlation of bank-level shifts, Chronos-2 vs boosting: 0.31. Extremes come from tiny or already-distressed banks (cert 59190: baseline 47% → adverse 253%; cert 22653: −759 bp). For the paper, Chronos-2's macro response should be described as weak and partly wrong-signed; report scenario shifts loan-weighted and trimmed.

**December 3, 2026 — flood-exposure data scoping (API probes, nothing downloaded in bulk).**
- *Bank geography:* FDIC Summary of Deposits, `https://api.fdic.gov/banks/sod`, one row per branch per June 30 survey (`YEAR`), keyed to our `CERT`, with county FIPS `STCNTYBR`, branch deposits `DEPSUMBR`, lat/long. 86,069 branch rows in 2001 and 76,727 in 2024, so 2001–2026 is roughly two million rows (a few hundred API pages). Weights for origin quarter t should use the latest survey dated at or before t (June 30 of the same or prior year), never a later one.
- *Disasters:* OpenFEMA `DisasterDeclarationsSummaries` (v2) has 70,699 county-level declaration rows with `fipsStateCode`+`fipsCountyCode`, `incidentType` (filter Flood, Hurricane, Severe Storm), `incidentBeginDate`, `declarationDate`. Timing for a real-time feature: use `declarationDate` ≤ origin.
- *NFIP claims:* the v2 `FimaNfipClaims` endpoint returned a non-JSON error page and v3 returned 404 today; FEMA's notice says v2 was frozen on 2026-06-01 in favour of a v3 page. Recheck the current endpoint (or the bulk CSV on fema.gov/openfema-data-page) before relying on it; fields include `countyCode`, `dateOfLoss`, `yearOfLoss` and paid amounts.
- *Proposed feature:* for each bank-origin, deposit-weighted share of branch deposits in counties with a flood-type declaration in the prior 4 quarters (and, if NFIP works, deposit-weighted NFIP paid claims per county). Branch deposits proxy lending exposure; caveats are out-of-footprint lending and online banks. Compare boosting with and without the feature on the same bank-origins.

**December 3, 2026 — loan-denominator differences resolved as mostly rounding.** Rejoined the 2010 filing matches to the FDIC API fields LNLS, LNLSGR, LNLSGRS, UNINC, LNLSNET and LNATRES (results/reconciliation/denominator_check.py, denom_2010Q1.csv, denom_2010Q2.csv). LNLSGR is the right field: it equals RCFD2122 (domestic fallback RCON2122) exactly for 92% of banks, versus 69% for LNLS and LNLSGRS, which add unearned income. Of the 1,137 differences, 1,123 are ±1–2 thousand dollars (rounding in one of the two sources). Only 14 March 2010 rows differ by more, and 7 of those by more than 1% of loans (certs 58991 +14.8%, 3036 −7.5%, 25330 +7.3%, then 33761, 58579, 7472 at 1–2%). June 2010 has none, which points to amended March filings rather than a field-definition problem. In the holdout era there is no independent filing source in the repo; within FDIC data LNLS and LNLSGR differ for about 18% of banks in 2019Q3, 2024Q3 and 2026Q3, but by at most 0.5% of loans at the 99th percentile, so the choice of loan field cannot drive the model ranking. A direct FFIEC bulk Call Report check for one holdout quarter remains optional.

**December 3–4, 2026 — Chronos-2 LoRA fine-tune (local CPU, branch chronos-run 8150edd).** `chronos_lora.py` with the frozen spec (LoRA, lr 1e-5, 1,000 steps, batch 256, series through 2015Q4, 10,791 training series, no validation); training took 47 min on CPU (final train loss 0.95), scoring ran to completion (log: results/empirical-through-2026Q3-chronos/chronos2_lora.log, adapter in chronos2_lora_ckpt/). Common sample of 109,387 bank-origins, MAE / RMSE / loan-weighted MAE / split coverage: zero-shot 16.8 / 124 / 26.1 / 90.8%, LoRA 17.5 / 129 / 27.0 / 89.9%. Fine-tuning on the fit window did not help overall and hurt most at the COVID origins (2020Q1 MAE 53.6 vs 42.8 zero-shot vs 27.2 boosting). It did make the scenario response more plausible: median adverse-minus-baseline 5.1 bp (zero-shot 1.9), loan-weighted 27.5 bp (zero-shot 14.2, boosting 105.9), wrong-signed responses 1% (zero-shot 12%). Interval variants, all models: split and adaptive ACI land near 90% (Chronos-2 widths about 72–88 bp vs boosting 71–79 bp, OLS 106–162 bp); normalized intervals undercover everywhere (77–86%); size-group (Mondrian) intervals give the narrowest Chronos-2 bands (69 bp) at 89–90% coverage.

**December 4, 2026 — first flood-exposure test (main cf0c4ea + vectorized flood_feature.py).** `python3.11 flood_data.py 2000 2026` cached FEMA DisasterDeclarationsSummaries v2 (70,699 rows) and FDIC Summary of Deposits branches for every June 30 survey 2000–2026 (75,859–87,785 branches a year) under data/fema and data/sod. `python3.11 flood_feature.py data/empirical-through-2026Q3 results/flood-through-2026Q3` builds, per bank-quarter, the deposit share in counties with a Flood, Hurricane, Severe Storm, Coastal Storm, Tropical Storm or Typhoon declaration in the past four quarters (flood_past, known at the origin) and in the next four (flood_future, the realized path). SOD weights cover 97–99% of bank-quarters in every year. Boosting refit with identical settings reproduces the baseline exactly (MAE 23.04 bp). Adding flood_past gives 23.89 bp, and adding both 26.71 bp; loan-weighted MAE 19.78 → 20.38 → 20.48. Among holdout rows with more than 25% of deposits in later-declared counties (26,049 rows), MAE is 19.70 → 20.07 → 20.79. So this coarse declaration-based exposure adds no predictive value, in line with the modest bank effects in NY Fed SR 990. Declarations are broad (about a quarter of holdout rows exceed 25% future exposure); sharper measures to try next are NFIP paid claims per county (endpoint down on Dec 3), declaration counts or severity, and a hit-only interaction.

**December 4, 2026 — NFIP claims flood measure.** The OpenFEMA claims API returns 404, but the bulk file is published: https://www.fema.gov/about/reports-and-data/openfema/v3/NfipClaimsV3.parquet (v3, last modified 2026-11-16, 108 MB, 2,731,064 claims), saved as data/fema/nfip/NfipClaimsV3.parquet with SHA256SUMS. flood_feature.py now also builds nfip_past / nfip_future: the deposit-weighted log(1 + NFIP dollars paid on building, contents and ICC) in the bank's counties, by quarter of loss, over t−3..t and t+1..t+4; it also fits pooled OLS (missing exposure set to 0). Holdout MAE, same 109,387 bank-origins: boosting 23.04 → 28.22 with nfip_past and 26.89 with both; OLS 35.03 → 37.38 and 38.51. Declaration shares gave 23.89 / 26.71 (boosting) and 35.35 / 35.51 (OLS). No flood measure improves either model, overall or among heavily exposed banks. The larger boosting loss with claims dollars suggests the model latches onto era-specific claim surges in the fit window (2005, 2008, 2012, 2017). Caveat: claims are dated by loss, but payments arrive later, so nfip_past is slightly optimistic about real-time availability. For the paper this is a clean null result for the flood extension.

**December 4, 2026 — NFIP v2 cross-check and flood residual test.** Komal's FimaNfipClaimsV2.parquet (frozen 2026-06-01; copied to data/fema/nfip, hash in SHA256SUMS) has 2,721,780 claims and $89.7bn paid, versus 2,731,064 and $90.0bn in v3; yearly totals agree to within about $0.06bn in every year checked (2017–2025), so v3 is kept as the source. `python3.11 flood_residuals.py results/empirical-through-2026Q3-chronos results/flood-through-2026Q3` asks whether banks with high realized flood claims lose more than the models predict. They do not. Mean residuals (actual − prediction) are flat across exposure bands except the top 1% (636 rows, 137 banks, +31 bp for boosting and Chronos-2). That excess comes entirely from one small bank, cert 57083, whose 2023 loss rates of 120–141% of loans account for more than all of the excess; dropping the largest 1% of residuals gives −4.3 bp. Within-origin slopes of the boosting residual on exposure are insignificant (claims 0.22 bp per log unit, SE 0.22; declaration share −1.7 bp, SE 1.5). A side finding for the paper: boosting's median residual is about −10 bp in every band, so it systematically overpredicts the typical bank (squared-error fit to a right-skewed target), while Chronos-2's median residual is about 0.

**December 4, 2026 — significance tests and hybrid stress model.** `significance.py`: Diebold–Mariano tests on the 24 per-origin average loss differentials (Newey–West, 3 lags, Harvey–Leybourne–Newbold correction) and a 90% model confidence set (Tmax, moving-block bootstrap over origins, block 4, 5,000 draws). On equal-weighted absolute error, Chronos-2 zero-shot beats boosting by 6.4 bp (p = 0.011), and the MCS keeps only the two Chronos-2 models. On loan-weighted absolute or squared error, Chronos-2 and boosting cannot be separated (p ≈ 0.5–0.6) and the MCS keeps both. LoRA vs zero-shot is never significant. `chronos_nochange.py` (branch chronos-run) reran Chronos-2 on the holdout with unemployment and GDP growth held at origin values. `hybrid.py` = Chronos-2(no change) + [boosting or OLS (realized path) − same model (no change)]; the refit reproduces forecasts.csv exactly. Hybrid with boosting: MAE 20.1 bp, loan-weighted MAE 19.9 bp (boosting 23.0 / 19.8; Chronos-2 16.8 / 26.1), so it keeps boosting's large-bank accuracy and most of Chronos-2's typical-bank accuracy, but it is in neither MCS on equal-weighted absolute error. Hybrid with OLS fails (MAE 52.1 bp; OLS macro responses are too large). Fed scenario: the boosting hybrid starts from Chronos-2's baseline (55.6 bp loan-weighted) and adds boosting's response (adverse 161.5 bp loan-weighted; median bank +41 bp), giving a stress model whose baseline is the most accurate forecaster and whose macro sensitivity is economically sized.

**December 6, 2026 — what drives boosting's stress response (stress_drivers.py, run on main's code).** Exact two-group Shapley split of the 2025Q4 severely-adverse-minus-baseline shift into the unemployment path and the GDP-growth path. Boosting: median bank +41.3 bp = unemployment +14.0 + GDP +27.3; loan-weighted +105.9 = +19.8 + 86.1; both parts are positive for every bank, so its signs are economically right. Pooled OLS: +66.8 = unemployment +103.1 and GDP **−36.3** for every bank, i.e. OLS says a GDP contraction lowers losses; its stress number is a wrong-signed GDP effect offset by a large unemployment effect. Boosting's shift rises with size (median 36 bp smallest quartile to 57 bp largest) and with recent losses (40 bp lowest to 61 bp highest trailing-rate quartile). Partial dependence on a flat unemployment path (GDP at baseline): the median-bank prediction is flat (12–13 bp) up to 7.5%, jumps at 8.5–10.5% (26 → 49 bp) and is flat again above 10.5%, because the fit window (through 2015Q4) never saw path values above 9.9%; tree models cannot extrapolate past the 2009–10 peak. Outputs: stress_drivers_by_bank.csv, stress_drivers_summary.csv, stress_partial_dependence.csv in results/empirical-through-2026Q3-chronos.
