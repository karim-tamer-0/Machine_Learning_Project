# Agglomerative final run notes

Generated: 2026-12-18T02:22:00.653892+00:00
Final artifact set: `with_adr`
Selected weighting: `variance_matched`

## Final model

| artifact_set | weighting | representation | config_id | linkage | metric | k | fit_sample_rows | assigned_full_rows | tree_source | tree_path | center_method |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with_adr | variance_matched | main | complete_manhattan | complete | manhattan | 4 | 10000 | 49859 | deployed_grid_tree | artifacts/clustering/agglomerative/linkage/variance_matched/complete_manhattan_Z.npy | coordinate_median |

The seed-42 tree-cut labels are authoritative. All other rows are assigned to the nearest center without refitting the model.

## Nearest-center vs tree-label agreement (seed-42 sample)

- Adjusted Rand Index: **0.729636**
- Matching rows: **9,016 of 10,000**
- Matching share: **0.901600**

## Final metrics

| artifact_set | weighting | config_id | linkage | metric | k | silhouette | silhouette_metric | silhouette_is_metric_matched | davies_bouldin | calinski_harabasz | sample_min_cluster_share | full_min_cluster_share | sample_valid | full_valid | tree_vs_nearest_ari | tree_vs_nearest_matching_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| with_adr | variance_matched | complete_manhattan | complete | manhattan | 4 | 0.177420 | manhattan | True | 2.361495 | 1044.478881 | 0.110300 | 0.107162 | True | True | 0.729636 | 0.901600 |

Metric note: Final tuned model uses manhattan silhouette; baseline uses euclidean. Silhouettes are measured in different metrics and are not distance-identical, so they are not a like-for-like improvement. Davies-Bouldin and Calinski-Harabasz are Euclidean-based diagnostics even for the Manhattan model.

## Baseline vs tuned

| weighting | model_role | config_id | linkage | metric | k | silhouette | silhouette_metric | davies_bouldin | calinski_harabasz | min_cluster_share | delta_silhouette_vs_baseline | delta_davies_bouldin_vs_baseline | delta_calinski_harabasz_vs_baseline | metric_matches_baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| norm_based | baseline | ward_euclidean | ward | euclidean | 8 | 0.126137 | euclidean | 1.825131 | 1276.002579 | 0.061300 | 0.000000 | 0.000000 | 0.000000 | True |
| norm_based | tuned | ward_euclidean | ward | euclidean | 3 | 0.135542 | euclidean | 2.178051 | 1695.252176 | 0.253000 | 0.009405 | 0.352920 | 419.249597 | True |
| variance_matched | baseline | ward_euclidean | ward | euclidean | 8 | 0.126130 | euclidean | 2.159616 | 778.186579 | 0.033300 | 0.000000 | 0.000000 | 0.000000 | True |
| variance_matched | tuned | complete_manhattan | complete | manhattan | 4 | 0.177420 | manhattan | 2.361495 | 1044.478881 | 0.110300 | 0.051289 | 0.201879 | 266.292302 | False |

- `norm_based` Davies-Bouldin: 1.825131 -> 2.178051 (+0.352920).
- `variance_matched` Davies-Bouldin: 2.159616 -> 2.361495 (+0.201879).

- `norm_based` Ward/Euclidean near-tie: k=3 silhouette 0.135542 vs k=7 0.135098 (difference +0.000444). k=7 fails the meaningful-gap rule: Delta(7)=7.348051 < top-3 threshold 7.443155.

## Per-linkage informational table

This table is informational only. The Ward/Euclidean best valid candidate is shown next to the fixed baseline for a like-for-like (same linkage and metric) comparison.

| weighting | row_role | linkage | config_id | metric | k | silhouette | davies_bouldin | calinski_harabasz | min_cluster_share | gap_meaningful | is_deployed | like_for_like_note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| norm_based | baseline | ward | ward_euclidean | euclidean | 8 | 0.126137 | 1.825131 | 1276.002579 | 0.061300 | False | False | Fixed baseline (Ward/Euclidean/k=8); reference row for the Ward/Euclidean best-valid candidate. |
| norm_based | per_linkage_best_valid | ward | ward_euclidean | euclidean | 3 | 0.135542 | 2.178051 | 1695.252176 | 0.253000 | True | True | Same linkage and metric as the baseline (Ward/Euclidean); direct like-for-like comparison. |
| norm_based | per_linkage_best_valid | average |  |  |  |  |  |  |  |  | False | Average linkage; informational only and not like-for-like with the Ward/Euclidean baseline. |
| norm_based | per_linkage_best_valid | complete | complete_euclidean | euclidean | 3 | 0.109500 | 2.337938 | 1452.529656 | 0.330700 | True | False | Complete linkage; informational only and not like-for-like with the Ward/Euclidean baseline. |
| variance_matched | baseline | ward | ward_euclidean | euclidean | 8 | 0.126130 | 2.159616 | 778.186579 | 0.033300 | False | False | Fixed baseline (Ward/Euclidean/k=8); reference row for the Ward/Euclidean best-valid candidate. |
| variance_matched | per_linkage_best_valid | ward | ward_euclidean | euclidean | 3 | 0.128562 | 2.382084 | 1095.010649 | 0.150300 | True | False | Same linkage and metric as the baseline (Ward/Euclidean); direct like-for-like comparison. |
| variance_matched | per_linkage_best_valid | average |  |  |  |  |  |  |  |  | False | Average linkage; informational only and not like-for-like with the Ward/Euclidean baseline. |
| variance_matched | per_linkage_best_valid | complete | complete_manhattan | manhattan | 8 | 0.193531 | 2.230679 | 619.584264 | 0.024300 | False | False | Complete linkage; informational only and not like-for-like with the Ward/Euclidean baseline. |

- Selected weighting `variance_matched` like-for-like Ward/Euclidean: baseline k=8 silhouette 0.126130, DB 2.159616, CH 778.186579; Ward best valid k=3 silhouette 0.128562, DB 2.382084, CH 1095.010649. Differences: silhouette +0.002432, DB +0.222468, CH +316.824069.

- The deployed tuned model for `variance_matched` is `complete_manhattan` (k=4, metric `manhattan`). Its silhouette 0.177420 is not like-for-like with the baseline's 0.126130 (`euclidean`) because the metrics differ.

## Ablations (frozen deployed configuration per weighting)

| weighting | representation | config_id | linkage | metric | k | silhouette | davies_bouldin | calinski_harabasz | min_cluster_share | ari_vs_main | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| norm_based | main | ward_euclidean | ward | euclidean | 3 | 0.135542 | 2.178051 | 1695.252176 | 0.253000 | 1.000000 | True |
| norm_based | no_adr | ward_euclidean | ward | euclidean | 3 | 0.159505 | 1.989683 | 2130.025381 | 0.186400 | 0.224509 | True |
| norm_based | no_customer_type | ward_euclidean | ward | euclidean | 3 | 0.159273 | 1.994327 | 1878.119717 | 0.265300 | 0.574810 | True |
| norm_based | is_prt | ward_euclidean | ward | euclidean | 3 | 0.150674 | 2.079940 | 1733.085940 | 0.224100 | 0.682151 | True |
| variance_matched | main | complete_manhattan | complete | manhattan | 4 | 0.177420 | 2.361495 | 1044.478881 | 0.110300 | 1.000000 | True |
| variance_matched | no_adr | complete_manhattan | complete | manhattan | 4 | 0.187673 | 2.180648 | 788.995153 | 0.029700 | 0.465446 | True |
| variance_matched | no_customer_type | complete_manhattan | complete | manhattan | 4 | 0.129605 | 2.821358 | 554.268821 | 0.032600 | 0.283348 | True |
| variance_matched | is_prt | complete_manhattan | complete | manhattan | 4 | 0.138223 | 2.589441 | 641.982722 | 0.046800 | 0.241981 | True |

## Block diagnostics (selected weighting, seed-42 tree labels)

| block | block_type | n_columns | ssb | sst | eta2 | contribution |
|---|---|---|---|---|---|---|
| LeadTime | numeric_standardized | 1 | 152.022344 | 9977.511783 | 0.015236 | 0.006120 |
| ADR | numeric_standardized | 1 | 2930.515431 | 10124.539073 | 0.289447 | 0.117968 |
| Adults | numeric_standardized | 1 | 1499.906905 | 10119.084923 | 0.148226 | 0.060379 |
| TotalNights | numeric_standardized | 1 | 127.948473 | 9946.531238 | 0.012864 | 0.005151 |
| HasChildren | binary_flag_unscaled | 1 | 41.926136 | 895.997500 | 0.046793 | 0.001688 |
| HasWeekendNight | binary_flag_unscaled | 1 | 6.559564 | 2446.417600 | 0.002681 | 0.000264 |
| month_pair | cyclic_pair | 2 | 56.112869 | 10006.225441 | 0.005608 | 0.002259 |
| Meal | categorical_one_hot | 3 | 7105.797679 | 9941.646488 | 0.714751 | 0.286044 |
| MarketSegment | categorical_one_hot | 7 | 1269.786779 | 10186.711441 | 0.124651 | 0.051115 |
| ReservedRoomType | categorical_one_hot | 6 | 4160.411632 | 9997.684895 | 0.416138 | 0.167478 |
| CustomerType | categorical_one_hot | 4 | 7394.082914 | 10468.187633 | 0.706338 | 0.297649 |
| Country | categorical_one_hot | 16 | 96.522569 | 9978.410468 | 0.009673 | 0.003886 |

`Contribution_ADR` for `variance_matched` is **0.117968**.

## Interpretability

- `norm_based`: passes=True, failing_clusters=0, failing_checks=0.
- `variance_matched`: passes=True, failing_clusters=0, failing_checks=0.

## Five-seed stability and weighting decision

| weighting | model_role | config_id | linkage | metric | k | full_mean | corrected_macro_mean | full_minus_corrected |
|---|---|---|---|---|---|---|---|---|
| norm_based | tuned | ward_euclidean | ward | euclidean | 3 | 0.723609 | 0.722641 | 0.000967 |
| norm_based | anchor | ward_euclidean | ward | euclidean | 8 | 0.631962 | 0.632136 | -0.000174 |
| variance_matched | tuned | complete_manhattan | complete | manhattan | 4 | 0.437938 | 0.437772 | 0.000166 |
| variance_matched | anchor | ward_euclidean | ward | euclidean | 8 | 0.708550 | 0.707684 | 0.000867 |

- Deployed tuned mean pairwise ARI: `variance_matched` 0.437938 (corrected 0.437772) vs `norm_based` 0.723609 (corrected 0.722641).
- Anchor comparison: `norm_based` full 0.631962 / corrected 0.632136; `variance_matched` full 0.708550 / corrected 0.707684.
- Stability comparisons conflict: tuned comparison favors `norm_based`, anchor comparison favors `variance_matched`. Interpretability was invoked; both weightings pass, so the locked final-tie default selected `variance_matched` (`final_tie_default_used=True`).
- Overlap-correction effect: maximum absolute full-minus-corrected difference across all stability rows is 0.000967 (at most 0.001). Full-panel ARI is slightly optimistic because non-42 draws overlap the seed-42 reference panel; the `U_s` correction is partial.

## ADR-dominance check

- Selected weighting: `variance_matched`.
- `Contribution_ADR` = 0.117968 (condition 1 requires >= 0.30: False).
- `ARI(Main, No-ADR)` = 0.465446 (condition 2 requires < 0.60: True).
- Both conditions hold: False. Final artifact set: `with_adr`. ADR remains in the Main model; partial dominance is reported, not acted on.

## Post-hoc outcome summary

**POST-HOC DESCRIPTIVE ONLY; NOT USED FOR FITTING, TUNING, SCORING, SELECTION, INTERPRETABILITY OR WEIGHTING.** The table is a descriptive summary of an already frozen model. It includes cancellation rate and other excluded outcome/post-booking columns. It is not used for fitting, tuning, scoring, selection, interpretability or weighting.

| row_type | cluster | n_rows | share | cancellation_rate | canceled_count | reservation_status_top | mean_BookingChanges | mean_TotalOfSpecialRequests | mean_DaysInWaitingList | mean_PreviousCancellations | top_DepositType | top_DistributionChannel | share_Agent_present | share_Company_present |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| population |  | 49859 | 1.000000 | 0.309392 | 15426 | Check-Out | 0.233478 | 0.720572 | 0.782266 | 0.034096 | No Deposit | TA/TO | 0.905233 | 0.044345 |
| cluster | 0 | 21998 | 0.441204 | 0.287208 | 6318 | Check-Out | 0.210246 | 0.725839 | 0.502637 | 0.049959 | No Deposit | TA/TO | 0.871807 | 0.063915 |
| cluster | 1 | 13244 | 0.265629 | 0.356463 | 4721 | Check-Out | 0.212247 | 0.811839 | 0.013893 | 0.014195 | No Deposit | TA/TO | 0.939369 | 0.020538 |
| cluster | 2 | 5343 | 0.107162 | 0.187909 | 1004 | Check-Out | 0.532660 | 0.404080 | 5.141868 | 0.055961 | No Deposit | TA/TO | 0.834550 | 0.096949 |
| cluster | 3 | 9274 | 0.186005 | 0.364783 | 3383 | Check-Out | 0.146539 | 0.760082 | 0.031162 | 0.012292 | No Deposit | TA/TO | 0.976493 | 0.001617 |

## Limitations

- The deployed `variance_matched` tuned model has mean pairwise stability ARI 0.438, well below the `norm_based` tuned model's 0.724. Stability was not the deciding factor because the tuned and anchor comparisons conflicted.
- Within `variance_matched`, representation ablations give ARI vs Main of 0.465 (No-ADR), 0.283 (No-CustomerType) and 0.242 (IsPRT). ADR shows partial dominance only: Contribution_ADR 0.118 is below 0.30 while ARI(Main, No-ADR) 0.465 is below 0.60, so only one ADR condition is met.
- Overlap correction changes the stability means by at most 0.001 (maximum observed 0.000967). The correction is partial.
- The interpretability checklist has low discriminating power with the locked margins (0.05 share difference and 0.5 pooled SD): both weightings pass with zero failing clusters and zero failing checks. Passing the checklist does not by itself establish strong substantive separation.
- The `variance_matched` tuned model uses a manhattan silhouette while its baseline uses euclidean; these silhouettes are not distance-identical. Davies-Bouldin and Calinski-Harabasz are Euclidean-based diagnostics even for the Manhattan model.
- Full-panel stability ARI is slightly optimistic because non-42 training draws overlap the seed-42 reference panel.

## Output files

- `artifacts/clustering/agglomerative/final/with_adr/variance_matched/centers.csv`
- `artifacts/clustering/agglomerative/final/with_adr/variance_matched/final_bundle.joblib`
- `outputs/Clustering/agglomerative/figures/clusters_pca_2d.png`
- `outputs/Clustering/agglomerative/figures/dendrogram.png`
- `outputs/Clustering/agglomerative/final/assignments.csv`
- `outputs/Clustering/agglomerative/final/baseline_vs_tuned.csv`
- `outputs/Clustering/agglomerative/final/block_diagnostics.csv`
- `outputs/Clustering/agglomerative/final/block_variance_table.csv`
- `outputs/Clustering/agglomerative/final/cluster_profiles.csv`
- `outputs/Clustering/agglomerative/final/final_metrics.csv`
- `outputs/Clustering/agglomerative/final/model_summary.json`
- `outputs/Clustering/agglomerative/final/per_linkage_best_valid.csv`
- `outputs/Clustering/agglomerative/final/posthoc_outcome_summary.csv`
- `outputs/Clustering/agglomerative/final/run.log`
- `outputs/Clustering/agglomerative/final/run_metadata.json`
- `outputs/Clustering/agglomerative/final/run_notes.md`

## Provenance

- Spec commit SHA: `0423de97b3a960493b2dfaee135e104876f6e0cb`
- Preprocessing metadata SHA-256: `ac33a766a8801783923f4e71496eece10d205eff66c332cd273543e8d198ad20`
- Started (UTC): 2026-12-18T02:21:54.844749+00:00
- Finished (UTC): 2026-12-18T02:22:00.653892+00:00
- Stage elapsed: 5.81 s
- Environment: {"matplotlib": "3.11.2", "numpy": "2.5.4", "pandas": "3.1.0", "platform": "Windows-11-10.0.26300-SP0", "python": "3.15.2", "scikit_learn": "1.9.1", "scipy": "1.18.1"}
