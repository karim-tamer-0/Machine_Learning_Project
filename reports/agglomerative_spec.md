# Agglomerative Clustering Specification (Locked Before Modeling Results)

Status: approved specification for Task C agglomerative clustering. All thresholds,
selection rules and decision rules in this document are fixed before any clustering
score is computed. Changes after results exist must be reported as post-hoc and must not
silently replace this specification.

## 1. Objective and analysis point

- Build agglomerative hierarchical clustering for the CSE382 H2 City Hotel project.
- The analysis point is booking creation time: every clustering feature must be known
  when the booking is made.
- Clustering is unsupervised. `IsCanceled`, `ReservationStatus` and all other outcome or
  post-booking columns are never used for fitting, tuning, scoring, interpretability
  decisions, weighting decisions or model selection. They may appear only as
  clearly-labelled post-hoc descriptive summaries of an already frozen model.
- The team's three clustering algorithms are agglomerative clustering, K-Means and GMM.
  This specification covers only the agglomerative pipeline.

## 2. Preprocessing contract (implemented)

Authoritative input: `data/H2.csv` (79,330 rows x 31 columns; SHA-256
`6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`), byte-identical to
the original H2 dataset. Preprocessing code:
`src/Preprocessing/Clustering/agglomerative_preprocessing.py`.

### 2.1 Feature contract and leakage audit

Clustering inputs in the Main representation:

- Numeric: `LeadTime`, `ADR`, `Adults`, `TotalNights`.
- Flags (unscaled 0/1): `HasChildren`, `HasWeekendNight`.
- Cyclic month pair: `month_sin`, `month_cos` from `ArrivalDateMonth`.
- Categorical one-hot blocks: `Meal`, `MarketSegment`, `ReservedRoomType`,
  `CustomerType`, `Country` (top-15 + `Other`).

Excluded from all clustering features, with evidence retained in the leakage-audit table:
`IsCanceled`, `ReservationStatus`, `ReservationStatusDate` (outcome/post-booking);
`BookingChanges`, `AssignedRoomType`, `TotalOfSpecialRequests`, `DepositType`,
`DistributionChannel`, `DaysInWaitingList`, `Agent`, `Company`, `IsRepeatedGuest`,
`PreviousCancellations`, `PreviousBookingsNotCanceled`, `RequiredCarParkingSpaces`
(post-booking or non-booking-time information); `ArrivalDateYear`,
`ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` (redundant/calendar alternatives to the
cyclic month pair).

`ADR` remains in the Main model. The valid concern is its overlap with room type,
market segment and month and possible PMS-transaction origin, not "Task A target".
Removal is considered only through the predeclared ADR-dominance rule in Section 9.

### 2.2 Cleaning waterfall

1. Strip categorical whitespace.
2. Full-row deduplication.
3. Fill missing `Children` with 0.
4. Remove zero-night rows.
5. Remove zero-guest rows.
6. Remove `Adults <= 0`.
7. Remove `MarketSegment == Undefined`.
8. Remove `ADR == 5400`.
9. Feature-key deduplication on the final raw/engineered clustering key, before capping,
   transforms, grouping or encoding.

Actual waterfall: 79,330 -> full-row dedupe -25,902 -> 53,428 -> zero-night -288 ->
53,140 -> zero-guest -97 -> 53,043 -> `Adults <= 0` -219 -> 52,824 ->
`MarketSegment Undefined` -2 -> 52,822 -> `ADR == 5400` -1 -> 52,821 -> feature-key
dedupe -2,962 -> **49,859** final rows. Missing `Children`: 4 filled. All 219 removed
`Adults <= 0` rows had children/babies.

### 2.3 Caps, transforms, scaling

Caps are computed on the final 49,859-row population:

- `LeadTime`: p99 = 335.0 (492 rows capped).
- `ADR`: p99 = 238.442 (499 rows capped; kept, clipped, standardized, no skew transform).
- `TotalNights`: fixed long-stay cap = 14.0 (144 rows capped).

Predeclared transform rule: evaluate sqrt, Yeo-Johnson and log1p on capped `LeadTime` and
`TotalNights`; acceptable if `|skew| <= 0.5`; prefer sqrt, then Yeo-Johnson, then log1p;
otherwise choose the smallest `|skew|`. Decision made before any clustering score.

Chosen: `LeadTime` -> sqrt (skew 0.300286); `TotalNights` -> Yeo-Johnson, lambda
-0.121597 (skew 0.006387). All four numeric features are then standardized (variance 1
over the full cleaned population).

### 2.4 Category grouping

- `Meal`: `FB -> HB`; final levels `BB`, `HB`, `SC`.
- `ReservedRoomType`: levels with share < 1% (`C`, `G`) -> `Other`; final levels
  `A`, `B`, `D`, `E`, `F`, `Other`.
- `Country`: top 15 by frequency (`PRT`, `FRA`, `GBR`, `DEU`, `ESP`, `ITA`, `BEL`,
  `BRA`, `NLD`, `USA`, `CHE`, `IRL`, `AUT`, `CHN`, `SWE`) + `Other`; missing country
  (3 rows) -> `Other`. Alternative representation: binary `IsPRT`.
- Every categorical block encodes all `d` one-hot levels; no reference level is dropped.

### 2.5 Weighting variants

All 5 categorical blocks are encoded with all `d` levels. For a block with level shares
`p_l`, `S2 = sum_l p_l^2`:

- Norm-based: each column weight `1 / sqrt(d)`.
- Variance-matched: each column weight `1 / sqrt(1 - S2)`, giving block variance 1.

Cyclic month pair: norm weight `1/sqrt(2)` per column; variance-matched weight
`1/sqrt(Var(sin)+Var(cos))` per column.

Flags `HasChildren` and `HasWeekendNight` are unscaled 0/1 with weight 1 in both
weightings. Limitation recorded: forcing their variance to 1 would multiply
`HasChildren` by about 3.35; they are intentionally left unscaled.

Final block-variance facts (full cleaned population): all four standardized numeric
features variance 1.0 under both weightings; `Meal` norm variance 0.124077, VM 1.0;
`MarketSegment` 0.072944 / 1.0; `ReservedRoomType` 0.076732 / 1.0; `CustomerType`
0.063366 / 1.0; `Country` top-15+Other 0.055116 / 1.0; month pair 0.485471 / 1.0;
`HasChildren` 0.088957 both; `HasWeekendNight` 0.244381 both; `IsPRT` 0.177040 both.

Limitation recorded: `Country top-15 + Other` and `IsPRT` are not variance-equalized
under either weighting.

### 2.6 Representations and matrices

Under each weighting (`norm_based`, `variance_matched`), build four matrices:

- `main`: all features, ADR and CustomerType and Country top-15+Other included (44 columns).
- `no_adr`: Main minus ADR (43 columns).
- `no_customer_type`: Main minus CustomerType one-hot block (40 columns).
- `is_prt`: Main with the Country one-hot block replaced by binary `IsPRT` (29 columns).

All representations share one row order and the same fixed seed-42 10,000-row sample.
No model is refit on the full 49,859 rows. Remaining rows are assigned by nearest centers:
arithmetic cluster mean for Euclidean, coordinate-wise cluster median for Manhattan; ties
go to the lowest cluster label.

### 2.7 Sampling

- Sample size: 10,000 rows without replacement.
- Primary seed: 42.
- Stability seeds: 42, 43, 44, 45, 46.
- Every stability model is assigned to the seed-42 reference panel `R` by nearest centers
  for a symmetric comparison.
- Actual overlap of non-42 draws with seed-42 panel: seed 43 = 2,035; 44 = 2,013;
  45 = 1,987; 46 = 2,012.

## 3. Baseline, grid search and tuned model

### 3.1 Baseline

One agglomerative baseline per weighting:

- Ward linkage + Euclidean distance + `k = 8` on the seed-42 10,000-row Main sample.

`k = 8` is the team baseline stated in the committed README/report; the untracked `k = 4`
script is not authoritative. The same Ward + Euclidean + `k = 8` baseline is the shared
stability anchor under both weightings. Baseline is untuned by definition. If the
baseline fails the 1% cluster-size guard, it is still reported and flagged `valid = false`.

### 3.2 Grid search (not "tuning sweep")

The hyperparameter search is labelled explicitly as a **grid search** in code, output
paths, metadata (`method: "grid_search"`) and report.

- Search space: 5 linkage/metric configurations x `k = 3..12` = 50 candidates per
  weighting. Configurations:
  1. Ward + Euclidean (`ward_euclidean`)
  2. Average + Euclidean (`average_euclidean`)
  3. Average + Manhattan (`average_manhattan`)
  4. Complete + Euclidean (`complete_euclidean`)
  5. Complete + Manhattan (`complete_manhattan`)
- Optimization metric: metric-matched silhouette on the seed-42 sample, with constraints
  `k >= 3` and minimum cluster share `>= 0.01` (1% guard).
- No labels and no outcome columns are used anywhere in the grid search, metrics or
  selection.

### 3.3 Linkage trees, cut times and gap definition

For each weighting and each of the 5 configurations, build one SciPy linkage tree `Z`
(10,000 observations, 0-indexed rows) from the seed-42 Main sample in the weighting's
feature space. Record `tree_build_time_seconds` per `(weighting, configuration)`.

Call `scipy.cluster.hierarchy.cut_tree(Z, n_clusters=list(range(3, 13)))` once per tree
to obtain labels for all `k = 3..12`; record `cut_time_seconds` per `k`.

For `n = 10,000` and `k = 3..12`, define the merge-height gap exactly with the SciPy
linkage matrix `Z`:

`Delta(k) = Z[n - k, 2] - Z[n - k - 1, 2]`

That is, the height of the merge reducing `k` clusters to `k - 1` clusters minus the
height of the merge reducing `k + 1` clusters to `k` clusters. Use this same definition
for all 5 configurations. A unit test on a small synthetic tree with a known largest gap,
and a unit test with tied merge heights, are required.

A **meaningful jump** is defined per configuration: `Delta(k)` is at least the
third-largest value among `{Delta(3), ..., Delta(12)}`. Ties at the third-largest value
are included, so there are always at least three meaningful `k` values per configuration.
The candidate audit records `Delta(k)`, the top-3 threshold per configuration, and the
`gap_meaningful` flag for every candidate.

### 3.4 Deployed-model selection rule

Per weighting, from all valid candidates in the 50-candidate grid:

1. Exclude candidates failing `k >= 3` or minimum cluster share `>= 0.01`.
2. Consider valid candidates whose `gap_meaningful` flag is true.
3. Select the candidate with the highest metric-matched silhouette.
4. Ties: silhouette descending (tolerance `1e-12`), lower Davies-Bouldin, higher
   Calinski-Harabasz, smaller `k`, then fixed configuration order:
   `ward_euclidean`, `average_euclidean`, `average_manhattan`, `complete_euclidean`,
   `complete_manhattan`.
5. `supported_by_merge_heights` is true for the selected candidate.
6. Davies-Bouldin and Calinski-Harabasz are supporting evidence only, not gates.

Fallback (fixed before results):

- If valid candidates exist but none has a meaningful jump, select the highest-silhouette
  valid candidate using the same tie-breaks and flag
  `supported_by_merge_heights = false`.
- If no valid candidate exists at all, raise an error and select no model.
- There is no post-results manual fallback.

### 3.5 Baseline-vs-tuned comparison table

Per weighting, one table with 2 rows (baseline, tuned deployed model) and columns:
`weighting`, `model_role` (`baseline`/`tuned`), `k`, `linkage`, `metric`, `silhouette`,
`davies_bouldin`, `calinski_harabasz`, `min_cluster_share`, `fit_time_seconds`,
`valid`. This table can sit next to the team's K-Means and GMM rows.

Also save an informational grid-search summary table with the best valid candidate per
linkage (Ward; best of Euclidean/Manhattan for Average and Complete) for each weighting.
These per-linkage rows are **not** separate models and are not used for deployment.

Fit time for baseline and tuned comparison rows: a fresh standalone
`sklearn.cluster.AgglomerativeClustering` fit at that row's configuration, timed with
`time.perf_counter()` around `.fit()` only. For tuned rows, tree-cut labels are
authoritative for grid metrics; record `ARI(tree_cut_labels, sklearn_refit_labels)` as a
tie-handling audit. For ablations, record fresh standalone sklearn fit time the same way
and keep tree/cut times separate if tree labels are used.

Metric caveats in the report:

- Euclidean and Manhattan candidate silhouettes are each measured in their own metric;
  they are not distance-identical.
- Average/complete linkage candidates may be rejected by the 1% guard.
- Davies-Bouldin and Calinski-Harabasz are Euclidean-based diagnostics even for
  Manhattan runs; the Davies-Bouldin caveat is explicit.
- Our scores are in our own weighted feature space and are not directly comparable with
  K-Means and GMM scores unless the team agrees on a common representation.

## 4. Ablations

Using each weighting's frozen deployed configuration (same linkage, metric and `k`; no
retuning), on the same seed-42 sample:

- `main`, `no_adr`, `no_customer_type`, `is_prt`.
- Record metric-matched silhouette, Davies-Bouldin, Calinski-Harabasz, cluster sizes,
  minimum share, `ARI(representation, main)` within the same weighting, and fresh
  standalone sklearn fit time.
- Scores are compared only within the same weighting; no cross-weighting score
  comparison.
- The `no_adr` ablation fit (seed-42 labels and linkage matrix `Z`) is retained so that,
  if the ADR-dominance rule triggers, the final No-ADR model reuses this exact fit and
  linkage matrix, not a second fit.

## 5. Block diagnostics

For each weighting's deployed Main model, using seed-42 fitted labels, compute for all
12 blocks (`Meal`, `MarketSegment`, `ReservedRoomType`, `CustomerType`, `Country`,
`month_pair`, `ADR`, `LeadTime`, `Adults`, `TotalNights`, `HasChildren`,
`HasWeekendNight`) in the weighted final feature space:

- `SSB_b = sum over block columns of between-cluster sum of squares`.
- `SST_b = sum over block columns of total sum of squares`.
- `eta2_b = SSB_b / SST_b`.
- `Contribution_b = SSB_b / sum_all_blocks SSB_all`.

All 12 blocks are reported; `Contribution_b` sums to 1. The ADR-dominance rule uses
`Contribution_ADR` from the selected weighting's Main model.

## 6. Interpretability checklist (deterministic)

Evaluated on seed-42 10,000-row Main fitted labels for each weighting, in original units.
Every check produces PASS/FAIL/N/A per cluster with evidence values in
`interpretability_checks.csv`, plus failing-cluster and failing-check counts per
weighting.

Attribute universe (original variables, not one-hot levels, count as distinct
attributes):

- Continuous means: `LeadTime`, `ADR` if included, `Adults`, `TotalNights`. Margin:
  `0.5 x pooled SD`.
- Share variables: `HasChildren` (share 1), `HasWeekendNight` (share 1),
  `ArrivalDateMonth` (12 monthly shares), `Meal`, `MarketSegment`, `ReservedRoomType`,
  `CustomerType`, `Country` (top-15 + Other). For a share variable, difference is the
  maximum absolute level-share difference; margin is `0.05` (5 percentage points).

Pooled SD for cluster `c` vs pooled rest: `sqrt(((n_c - 1) s_c^2 + (N - n_c - 1)
s_rest^2) / (N - 2))`. Pairwise pooled SD: `sqrt(((n_c - 1) s_c^2 + (n_c' - 1) s_c'^2) /
(n_c + n_c' - 2))`. If pooled SD is zero, a continuous attribute differs iff absolute
mean difference `> 1e-12`.

Checks:

1. **Size guard:** PASS iff `n_c / N >= 0.01`.
2. **Not a near-duplicate:** FAIL if there exists another cluster `c'` such that no
   attribute reaches its margin between `c` and `c'` (pairwise pooled SD for continuous,
   5pp for shares). Both clusters in the failing pair fail. PASS if every other cluster
   differs on at least one attribute.
3. **Distinguished on at least two attributes:** compare cluster `c` to pooled rest;
   PASS iff at least two distinct attributes from the universe reach their margins.
4. **Not defined solely by a rare dummy:** a rare share level is any level with overall
   seed-42 share `< 0.01`. A distinguishing share variable is rare-dummy-driven if every
   level meeting the 5pp threshold is rare. PASS iff the cluster has at least one
   distinguishing attribute that is continuous or has at least one >=5pp-differing
   non-rare level (overall share >= 0.01). Thus clusters whose separation comes only from
   rare levels fail.
5. **Not merely a price band** (when ADR is included; otherwise N/A): FAIL if either
   (a) ADR is distinguishing vs pooled rest and no non-ADR attribute is distinguishing vs
   pooled rest, or (b) there exists another cluster `c'` for which ADR is the only
   attribute reaching the pairwise margin.

Aggregation:

- A weighting **passes interpretability** iff every cluster passes every applicable check
  and no near-duplicate pair exists.
- `failing_clusters` = number of distinct clusters with at least one failed applicable
  check. `failing_checks` = number of FAIL cells in the cluster x check table. Both are
  recorded per weighting. A near-duplicate pair failure counts against both clusters.
- N/A checks are not failures.

## 7. Stability and weighting decision

### 7.1 Five-seed stability

For each weighting and for both comparisons — (a) its deployed tuned configuration and
(b) the shared Ward + Euclidean + `k = 8` anchor — fit on each seed draw `S_s`,
`s = 42..46`, and assign all 10,000 seed-42 reference-panel rows to the fitted model by
nearest centers (mean Euclidean / median Manhattan; ties lowest label). Save all
reference-panel assignments.

- Full-panel stability: all 10 pairwise ARIs among the five seed partitions; report mean
  and pairwise matrix.
- Overlap-corrected stability: for each `s = 43..46`, restrict the reference panel to
  `U_s = R \ S_s`, compute all 10 pairwise ARIs among the five partitions on `U_s`, and
  average. Report each `s`-specific corrected mean, the macro-average across the four
  draws, and the full mean, corrected mean and difference side by side.
- State in the report that full-panel ARI is slightly optimistic because non-42 training
  draws overlap `R`, and that `U_s` is a partial correction because rows used by other
  non-42 draws may remain.

### 7.2 Decision rule

A weighting leads a stability comparison only if it is ahead by at least `0.05` in
**both** the full-panel and overlap-corrected means; otherwise that comparison is a
practical tie.

- Both comparisons favor the same weighting: that weighting wins if it passes
  interpretability.
- If interpretability is invoked (stability winner fails, or conflict/both comparisons
  tie):
  - exactly one weighting passes -> that weighting wins;
  - both pass -> final tie -> variance-matched default;
  - both fail -> weighting with fewer failing clusters wins; equal failing clusters ->
    variance-matched default.
- Final tie default: variance-matched weighting.
- The weighting choice is made with ADR included in both Main models. It is not reopened
  by the ADR rule.

## 8. ADR-dominance rule

Apply only to the **selected** weighting after the weighting decision, using seed-42
fitted labels on the same frozen configuration:

- Condition 1: `Contribution_ADR >= 0.30` in the selected weighting's deployed Main
  model.
- Condition 2: `ARI(Main, No-ADR) < 0.60`.

Both conditions must hold to trigger removal. If only one holds, ADR stays in Main and
the partial dominance is reported.

If triggered:

- The final model for the selected weighting is the frozen No-ADR model (same linkage,
  metric and `k`), reusing the existing No-ADR ablation fit and its linkage matrix `Z`
  for the final labels and dendrogram — no second fit and no retuning.
- Keep all with-ADR grid-search, selection, stability and decision artifacts untouched.
- Write regenerated outputs into a clearly named `final_no_adr` artifact set.
- `model_summary.json` names the final artifact set (`with_adr` or `final_no_adr`), and
  `assignments.csv`, `cluster_profiles.csv`, centers, PCA plot and dendrogram all come
  from that set; `adr_check.json` contains a pointer to the final artifact set.

Compute **everything downstream in the final feature space** for the selected set:
nearest centers, assignments for all 49,859 rows, profiles, block-variance table
(11 blocks when ADR absent), and five-seed tuned-config stability with overlap
correction. ADR summaries of those final clusters are placed only in the post-hoc
description section (ADR remains descriptive after removal; it is not used for fitting or
selection). These regenerated results describe the final selected model and do not
reopen the weighting decision; the shared `k = 8` anchor result remains the
weighting-selection control.

The non-selected weighting's ADR check is reported as information only and never
triggers removal.

## 9. Outputs and artifacts

Outputs under `outputs/Clustering/agglomerative/`:

- `grid_search/`: `grid_search_candidates.csv` (all 100 rows: 2 weightings x 5
  configurations x 10 k; columns include linkage, metric, k, silhouette, DB, CH,
  min_cluster_share, valid, tree_build_time_seconds, cut_time_seconds, Delta(k),
  gap_top3_threshold, gap_meaningful, selected), `grid_search_selection.json` (search
  space, optimization metric, constraints, no-label statement, selected config per
  weighting, supported_by_merge_heights), `baseline_metrics.csv`,
  `baseline_vs_tuned.csv` (2 rows per weighting, plus fit_time and refit ARI),
  `per_linkage_best_valid.csv` (informational only).
- `ablations/ablation_results.csv`.
- `block_diagnostics/block_diagnostics.csv`.
- `interpretability/interpretability_checks.csv`, `interpretability_summary.json`.
- `weighting/weighting_decision.json`, `stability_summary.csv`,
  `pairwise_ari_full.csv`, `pairwise_ari_overlap_corrected.csv`,
  `reference_panel_assignments.csv`.
- `adr_dominance/adr_check.json`.
- `final/`: `model_summary.json`, `assignments.csv` (all 49,859 rows), `cluster_profiles.csv`,
  `final_metrics.csv`, `block_diagnostics.csv`; No-ADR set under `final_no_adr/` when
  triggered.
- `figures/dendrogram.png`, `clusters_pca_2d.png` from the final artifact set (truncated
  10k-sample dendrogram; PCA is visualization only, not a clustering input or metric).
- `run_metadata.json`, `run.log`.

Artifacts under `artifacts/clustering/agglomerative/` (gitignored):

- `linkage/` saving `Z` per `(weighting, configuration)` and the No-ADR ablation tree if
  used for final labels/dendrogram.
- Fitted model metadata/centers, training sample labels, final bundle.

## 10. Implementation safeguards

- Use `cut_tree` once with all `k` values per tree; tied-heights test included.
- Save linkage matrices `Z` under artifacts for dendrogram use.
- Record SciPy, scikit-learn and NumPy versions (and Python/pandas/matplotlib) in output
  metadata. Record run start/end times, preprocessing metadata hash and spec commit SHA.
- Memory: `silhouette_score(..., metric="precomputed")` requires the square 10,000 x
  10,000 distance matrix (~800 MB float64); with the condensed vector for linkage, peak
  is about 0.8-1.2 GB. Free each matrix and run garbage collection before building the
  next weighting/metric matrix; log this behavior.
- Distance matrices and metrics: Euclidean and Manhattan silhouettes are computed in their
  own metric; state this in the report. DB and CH are Euclidean-based diagnostics with
  the Manhattan caveat stated.
- Save tree-cut vs standalone sklearn refit ARI for baseline/tuned; record fit times.
- Candidate audit includes top-3 gap threshold per configuration and the selected
  candidate's `supported_by_merge_heights` flag.
- Tests cover: synthetic known-gap tree, tied heights, exact k from cut_tree, nearest
  center assignment (mean/median, tie-break), 1% guard boundary, silhouette metric
  matching, overlap-corrected ARI logic, weighting decision cases with graded
  interpretability tie-break, ADR threshold boundaries and final_no_adr reuse/pointer,
  block diagnostic sums, timing columns, and output schemas.

## 11. Run-time estimate

Approximately 12-20 minutes for the full pipeline on this machine; baseline + grid search
checkpoint approximately 8-13 minutes. Actual measured times are recorded.

## 12. Locked thresholds summary

| Rule | Threshold |
|---|---|
| Minimum cluster share | `>= 0.01` (1%) |
| Grid search k range | `3..12` |
| Meaningful gap | top 3 gaps per configuration, ties included |
| Stability lead | `>= 0.05` in both full-panel and corrected ARI |
| ADR contribution | `>= 0.30` |
| ADR ARI | `< 0.60` |
| Interpretability share margin | `0.05` (5pp) |
| Interpretability continuous margin | `0.5` pooled SD |
| Rare dummy level | overall share `< 0.01` |
| Final tie default | variance-matched weighting |
