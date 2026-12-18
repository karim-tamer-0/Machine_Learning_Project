# Clustering (Task C): Final Baseline and Optimized Experiments

The clustering task explores booking segmentation in the City Hotel data. Three algorithms are evaluated in baseline and optimized forms:

- K-Means
- Gaussian Mixture Model (GMM)
- Agglomerative Hierarchical Clustering

## At a Glance

| Algorithm | Data Used | Features | Baseline | Tuned |
|---|---:|---:|---|---|
| K-Means | 53,055 bookings | 40 | K = 6 | K = 6 |
| GMM | 53,055 bookings | 40 | 9 components, full covariance | 6 components, full covariance |
| Agglomerative | 49,859 bookings | 44 | Ward / Euclidean, K = 8 | Complete / Manhattan, K = 4 |

> **Important comparison note:** K-Means/GMM use the `kg_preprocessing` representation and 53,055 rows. Agglomerative uses its own cleaning and feature-engineering pipeline, 49,859 rows, and a 10,000-row hierarchy sample. Therefore, cross-algorithm metric comparisons are descriptive rather than a controlled head-to-head benchmark.

---

## 1. Shared K-Means / GMM Preprocessing: `kg_preprocessing.py`

**Run:**

```bash
python -m src.Preprocessing.Clustering.kg_preprocessing
```

The script reads `H2.csv`, normalizes column names and text, removes exact duplicate rows, and retains bookings with at least one adult.

The resulting aligned feature/reference datasets contain **53,055 bookings**.

### Numerical Features

The numerical feature block contains:

- `lead_time`
- `adults`
- `total_of_special_requests`
- `children_merged`

`children_merged` is defined as the number of children plus one when the booking contains at least one baby.

Preprocessing steps:

- Invalid negative values are treated as missing.
- Missing numeric values are filled with column medians.
- `lead_time` and special requests are capped at the 99.5th percentile.
- Adults and merged children are capped at four.
- Numeric features are transformed with `RobustScaler` and clipped to the range `[-5, 5]`.

### Calendar and Categorical Handling

- Arrival month is encoded cyclically as `month_sin` and `month_cos`, keeping adjacent months close in the feature space.
- `is_weekend` marks Friday, Saturday, or Sunday and is weighted by 0.4.
- The 15 most frequent country codes are identified.
- Portugal remains its own group.
- Other recognized countries are mapped to continent groups.
- Remaining/unknown countries become `Others`.

The categorical blocks are:

- Meal
- Market Segment
- Distribution Channel
- Reserved Room Type
- Customer Type
- Deposit Type

Categories below 1% frequency are grouped as `Other`.

One-hot categorical columns and country groups are weighted by 0.4. Constant columns are removed.

### Final Representation

The final matrix has **40 numeric columns**. It is saved separately from the row-aligned reference CSV.

The following columns are not clustering inputs:

- ADR
- IsCanceled
- ReservationStatus
- ReservationStatusDate

The reference file is used only after fitting to describe the resulting segments.

**Scaling differences:**

- K-Means consumes this prepared matrix without an additional scaler in the current scripts.
- GMM fits a `FeatureScaler` on the training partition and standardizes non-binary columns while leaving 0/1 indicators unchanged.

---

## 2. K-Means: Baseline vs Tuned

K is evaluated from 2 to 10.

The final K is selected using three signals:

1. The training-distortion elbow.
2. Best validation Silhouette.
3. Lowest validation Davies–Bouldin score.

Both runs select **K = 6**.

The tuned run uses 40 Optuna trials to maximize validation Silhouette and minimize validation distortion. The final Pareto candidate is selected by equal average rank.

### Test Metrics

| Test Metric | Baseline | Tuned | Reading |
|---|---:|---:|---|
| Silhouette | 0.165439 | 0.168731 | Small improvement |
| Davies–Bouldin | 1.541126 | 1.516572 | Small improvement |
| Distortion | 1.745302 | 1.749830 | Slightly worse |

**Tuned parameters:**

```python
init = "random"
n_init = 20
max_iter = 300
tol = 0.001
```

The result is a modest mixed improvement, not a dramatic change.

### K-Means Baseline Profiles

Numeric values are cluster means; categorical values are the most common category.

| Cluster | Share | Typical Profile |
|---|---:|---|
| C0 | 18.94% | Lead time 37 d; September arrivals; ADR $108; 2.8 nights; BB/Online TA/room A; children mean 0.03; special requests 0.40. |
| C1 | 3.99% | Lead time 74 d; August arrivals; ADR $185; 3.3 nights; BB/Online TA/room F; children mean 1.84; special requests 0.68. |
| C2 | 20.94% | Lead time 37 d; March arrivals; ADR $88; 3.1 nights; BB/Online TA/room A; children mean 0.04; special requests 0.39. |
| C3 | 16.02% | Lead time 217 d; August arrivals; ADR $107; 3.7 nights; BB/Online TA/room A; children mean 0.07; special requests 0.50. |
| C4 | 15.35% | Lead time 70 d; August arrivals; ADR $121; 3.2 nights; BB/Online TA/room A; children mean 0.13; special requests 2.23. |
| C5 | 24.75% | Lead time 58 d; May arrivals; ADR $119; 2.9 nights; BB/Online TA/room A; children mean 0.03; special requests 0.41. |

### K-Means Tuned Profiles

| Cluster | Share | Typical Profile |
|---|---:|---|
| C0 | 3.42% | Lead time 74 d; August arrivals; ADR $192; 3.3 nights; BB/Online TA/room F; children mean 1.98; special requests 0.67. |
| C1 | 15.30% | Lead time 70 d; August arrivals; ADR $121; 3.2 nights; BB/Online TA/room A; children mean 0.13; special requests 2.23. |
| C2 | 24.09% | Lead time 45 d; March arrivals; ADR $94; 3.1 nights; BB/Online TA/room A; children mean 0.04; special requests 0.39. |
| C3 | 17.87% | Lead time 37 d; October arrivals; ADR $100; 2.9 nights; BB/Online TA/room A; children mean 0.03; special requests 0.40. |
| C4 | 15.40% | Lead time 222 d; August arrivals; ADR $107; 3.7 nights; BB/Online TA/room A; children mean 0.08; special requests 0.52. |
| C5 | 23.92% | Lead time 54 d; May arrivals; ADR $122; 2.9 nights; BB/Online TA/room A; children mean 0.05; special requests 0.43. |

### Interpretation

The recurring segments are distinguished mainly by:

- Lead time.
- Arrival season.
- ADR level (used for profiling only).
- Room type.
- Family/child presence.
- Stay length.
- Special-request intensity.

Several clusters share the same BB / Online TA / Transient / room-A pattern, so they are not six completely separate customer personas.

---

## 3. Gaussian Mixture Model (GMM): Baseline vs Tuned

The baseline searches 2–15 components and diagonal/full covariance, selecting the highest validation average log-likelihood.

The tuned run uses 60 Optuna trials across:

- Component count.
- Covariance type.
- Regularization.
- Initialization count.
- Initialization method.

It selects from the Pareto front by highest validation average log-likelihood, with a minimum component-size constraint.

### Test Metrics

| Test Metric | Baseline (9 Components) | Tuned (6 Components) |
|---|---:|---:|
| Silhouette | 0.159014 | 0.121317 |
| Davies–Bouldin | 1.825178 | 1.979565 |
| Calinski–Harabasz | 358.44 | 329.29 |
| Validation Average Log-Likelihood | 73.570286 | 69.911717 |

**Tuned parameters:**

```python
n_components = 6
covariance_type = "full"
reg_covar = 4.11e-6  # approximately
n_init = 1
init_params = "kmeans"
```

The baseline is stronger on all listed internal metrics and on validation average log-likelihood.

This is reported as-is: hyperparameter optimization does not guarantee better clustering on every diagnostic.

### GMM Baseline Profiles

Component shares and typical profiles (numeric medians; categorical modes):

| Component | Share | Typical Profile |
|---|---:|---|
| C0 | 11.67% | Lead time 58 d; August; ADR $99; 3 nights; SC/Online TA; room A; Transient; country FRA. |
| C1 | 7.13% | Lead time 30 d; May; ADR $94; 3 nights; SC/Online TA; room A; Transient; country PRT. |
| C2 | 55.33% | Lead time 64 d; August; ADR $113; 3 nights; BB/Online TA; room A; Transient; country PRT. |
| C3 | 1.48% | Lead time 82 d; August; ADR $87; 3 nights; BB/Online TA; room B; Transient; country PRT. |
| C4 | 4.34% | Lead time 40 d; October; ADR $104; 3 nights; BB/Online TA; room A; Contract; country PRT. |
| C5 | 0.51% | Lead time 20 d; October; ADR $85; 1 night; BB/Offline TA/TO; room A; Group; country PRT. |
| C6 | 4.17% | Lead time 5 d; November; ADR $79; 1 night; BB/Corporate; room A; Transient; country PRT. |
| C7 | 4.80% | Lead time 53 d; September; ADR $80; 3 nights; BB/Groups; room A; Transient-Party; country PRT. |
| C8 | 10.58% | Lead time 15 d; August; ADR $110; 2 nights; BB/Direct; room A; Transient; country PRT. |

### GMM Tuned Profiles

| Component | Share | Typical Profile |
|---|---:|---|
| C0 | 3.99% | Lead time 65 d; September; ADR $75; 3 nights; BB/Groups; room A; Transient-Party; country PRT. |
| C1 | 13.14% | Lead time 67 d; October; ADR $83; 3 nights; BB/Offline TA/TO; room A; Transient; country PRT. |
| C2 | 43.38% | Lead time 53 d; August; ADR $104; 3 nights; BB/Online TA; room A; Transient; country PRT. |
| C3 | 21.96% | Lead time 64 d; August; ADR $142; 3 nights; BB/Online TA; room D; Transient; country FRA. |
| C4 | 15.91% | Lead time 9 d; August; ADR $98; 1 night; BB/Direct; room A; Transient; country PRT. |
| C5 | 1.62% | Lead time 198 d; September; ADR $90; 2 nights; BB/Groups; room A; Transient; country PRT. |

GMM numeric profile values are medians and categorical values are modes.

The baseline has one dominant component containing 55.33% of bookings and a smallest component of 0.51%.

The tuned model's largest component contains 43.38% and its smallest 1.62%.

Small components should be interpreted cautiously.

---

## 4. Separate Agglomerative Preprocessing

**Run:**

```bash
python -m src.Preprocessing.Clustering.agglomerative_preprocessing
```

Agglomerative has a deliberately separate preprocessing contract.

Starting from 79,330 source rows, its cleaning waterfall is:

| Stage | Rows Remaining |
|---|---:|
| Raw H2 | 79,330 |
| Exact full-row deduplication | 53,428 |
| Remove zero-night bookings | 53,140 |
| Remove zero-guest bookings | 53,043 |
| Remove Adults ≤ 0 | 52,824 |
| Remove Undefined MarketSegment | 52,822 |
| Remove ADR = 5,400 data error | 52,821 |
| Feature-key deduplication | 49,859 |

### Feature Representation

The 44-feature representation uses:

- `LeadTime`
- `ADR`
- `Adults`
- `TotalNights`
- `HasChildren`
- `HasWeekendNight`
- Cyclic arrival-month features.
- One-hot blocks for Meal, MarketSegment, ReservedRoomType, CustomerType, and Country.

Numeric features are capped/transformed/scaled; category blocks are grouped and weighted.

The final selected weighting is `variance_matched`.

### ADR Dominance Audit

Unlike the K-Means/GMM matrix, ADR is an Agglomerative input feature.

The following columns are excluded from fitting and retained only for post-hoc analysis:

- `IsCanceled`
- `ReservationStatus`
- `ReservationStatusDate`

The ADR dominance audit measured:

- ADR block contribution: **11.80%**
- ARI(main, no-ADR): **0.465446**

The predeclared removal rule required both:

- Contribution ≥ 30%.
- ARI < 0.60.

Only the ARI condition was met, so ADR remained in the final model.

---

## 5. Agglomerative: Baseline vs Tuned

The hierarchy is built on a fixed **10,000-row sample**. The selected tree is then used to assign the full cleaned population of 49,859 bookings.

### Baseline vs Tuned

| Setting / Metric | Baseline | Tuned |
|---|---|---|
| Weighting | variance_matched | variance_matched |
| Linkage | Ward | Complete |
| Distance | Euclidean | Manhattan |
| Clusters | 8 | 4 |
| Silhouette | 0.126130 (Euclidean) | 0.177420 (Manhattan) |
| Davies–Bouldin | 2.159616 | 2.361495 |
| Calinski–Harabasz | 778.19 | 1044.48 |

> **Metric caveat:** Baseline and tuned Silhouette use different distance metrics, so 0.126130 and 0.177420 are not a like-for-like comparison. Davies–Bouldin and Calinski–Harabasz are Euclidean-based diagnostics and also need caution when interpreting the Manhattan solution.

### Full-Population Assignment

The full-population assignment uses nearest coordinate-median representatives rather than rebuilding a full hierarchy over all 49,859 bookings.

On the 10,000-row reference sample, this approximation achieved:

- ARI = **0.729636**
- Exact label agreement = **90.16%**
- Matching assignments = **9,016 / 10,000**

### Final Agglomerative Cluster Profiles

| Cluster | Share | Profile Summary |
|---|---:|---|
| C0 | 44.12% (21,998) | Broad standard segment: BB 97.23%, room A 96.46%, Online TA 62.07%, Transient 95.57%; mean ADR $101.45; mean lead time 75.11 days. |
| C1 | 26.56% (13,244) | Higher-rate room-D segment: mean ADR $148.11, room D 76.61%, BB 93.62%, Online TA 79.72%; children present in 17.86%. |
| C2 | 10.72% (5,343) | Longest lead time (108.02 days), lower mean ADR ($92.67), PRT share 38.85%, Offline TA/TO 36.91%, Transient-Party 95.51%. |
| C3 | 18.60% (9,274) | SC meal 96.08%, Online TA 92.29%, room A 98.71%, Transient 96.12%; shortest mean lead time (65.53 days). |

---

## 6. Visual Diagnostics and Saved Outputs

PCA figures are two-dimensional projections for inspection, not proof of clean separation.

Agglomerative's first two principal components explain:

- PC1: 18.47%
- PC2: 12.93%
- Combined: 31.40%

The dendrogram describes the sampled hierarchy.

### Main Outputs

```text
outputs/
└── Clustering/
    ├── kg_preprocessing.csv
    ├── kg_preprocessing_reference.csv
    ├── kmeans/
    │   ├── baseline/
    │   └── tuned/
    ├── gmm/
    │   ├── baseline/
    │   └── tuned/
    └── agglomerative/
        ├── preprocessing/
        ├── baseline/
        ├── grid_search/
        └── final/
```

The run folders contain:

- Assignments.
- Cluster sizes.
- Feature/reference profiles.
- Metrics.
- Optuna trials where applicable.
- PCA plots.
- Run summaries.

Agglomerative additionally stores:

- Dendrograms.
- Ablation/stability diagnostics.
- Block-weighting information.
- Metadata.

---

## 7. Reproduction Commands

Run from the repository root after installing requirements and configuring `.env`.

### K-Means / GMM Preprocessing

```bash
python -m src.Preprocessing.Clustering.kg_preprocessing
```

### K-Means

```bash
python -m src.clustering.kmeans.kmeans_baseline
python -m src.clustering.kmeans.kmeans_tuned
```

### GMM

```bash
python -m src.clustering.gmm.gmm_baseline
python -m src.clustering.gmm.gmm_tuned
```

### Agglomerative Preprocessing

```bash
python -m src.Preprocessing.Clustering.agglomerative_preprocessing
```

### Agglomerative Experiments

```bash
python -m src.clustering.agglomerative_baseline
python -m src.clustering.agglomerative_tuned
python -m src.clustering.agglomerative_final
```

### Required `.env` Variables

The K-Means/GMM scripts read these `.env` variables:

```env
H2_original_dataset=
output_kg_preprocessing=
reference_kg_preprocessing=
kmeans_baseline_output=
kmeans_tuned_output=
gmm_baseline_output=
gmm_tuned_output=
```

Use repository-relative paths in your local `.env`; do not commit machine-specific absolute paths.

---

## 8. Final Interpretation

Cluster numbers are arbitrary identifiers.

The profile descriptions summarize measured patterns; they do not establish:

- Causation.
- Customer motivations.
- Customer lifetime value.
- Profitability.
- Future cancellation behavior.

The results should be interpreted as descriptive booking segments rather than definitive customer personas or predictive business conclusions.