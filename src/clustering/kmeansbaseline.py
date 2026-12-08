import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from kneed import KneeLocator
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
import joblib
from dotenv import load_dotenv
load_dotenv()

# ------------------------------------------------------------
# Load the preprocessed data
# ------------------------------------------------------------

# Use the folder containing this .py file, not a Kaggle/Colab path.
DATA_PATH = os.getenv("preprocessed_dataset")

if not DATA_PATH:
    raise FileNotFoundError(
        "Could not find 'kmeans_cleaned_scaled.csv'. "
      
    )

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Dataset shape:", data.shape)


# ------------------------------------------------------------
# Set random seed
# ------------------------------------------------------------

SEED = 74


# ------------------------------------------------------------
# Determine range of K and calculate distortion
# ------------------------------------------------------------

K = range(1, 11)
distortions = []

for k in K:
    kmeanModel = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeanModel.fit(data)

    # Distortion = average distance of each point
    # to its nearest cluster centroid
    distances = cdist(
        data,
        kmeanModel.cluster_centers_,
        metric='euclidean'
    )

    distortion = np.mean(
        np.min(distances, axis=1)
    )

    distortions.append(distortion)


# Plot the elbow method using distortion
plt.figure(figsize=(8, 5))
plt.plot(K, distortions, 'bx-')
plt.xlabel('Values of K')
plt.ylabel('Distortion')
plt.title('The Elbow Method using Distortion')
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# Evaluate different K values using Silhouette and DBI
# ------------------------------------------------------------

# Sample 10,000 rows to make evaluation faster
sample_data = data.sample(n=min(10000, len(data)), random_state=42)

K_eval = range(2, 9)

silhouette_scores = []
davies_bouldin_scores = []

for k in K_eval:
    kmeans_model = KMeans(
        n_clusters=k,
        init='k-means++',
        random_state=42,
        n_init=10
    )

    labels = kmeans_model.fit_predict(sample_data)

    # Higher Silhouette Score is better
    sil_avg = silhouette_score(sample_data, labels)
    silhouette_scores.append(sil_avg)

    # Lower Davies-Bouldin Index is better
    db_score = davies_bouldin_score(sample_data, labels)
    davies_bouldin_scores.append(db_score)


# Display evaluation results in the terminal
k_evaluation = pd.DataFrame({
    'K': list(K_eval),
    'Silhouette Score': silhouette_scores,
    'Davies-Bouldin Index': davies_bouldin_scores
})

print("\nK-Means evaluation results:")
print(k_evaluation.to_string(index=False))


# Plot evaluation metrics
fig, ax1 = plt.subplots(figsize=(10, 5))

ax1.set_xlabel('Number of Clusters (K)')
ax1.set_ylabel('Silhouette Score (Higher is Better)', color='tab:blue')
ax1.plot(K_eval, silhouette_scores, color='tab:blue', marker='o')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.set_xticks(list(K_eval))

ax2 = ax1.twinx()
ax2.set_ylabel('Davies-Bouldin Index (Lower is Better)', color='tab:red')
ax2.plot(K_eval, davies_bouldin_scores, color='tab:red', marker='s')
ax2.tick_params(axis='y', labelcolor='tab:red')

plt.title('K-Means Cluster Evaluation Metrics')
plt.grid(True, alpha=0.3)
plt.show()


print("Best K according to Silhouette Score:",
      k_evaluation.loc[k_evaluation['Silhouette Score'].idxmax(), 'K'])

print("Best K according to Davies-Bouldin Index:",
      k_evaluation.loc[k_evaluation['Davies-Bouldin Index'].idxmin(), 'K'])


# ------------------------------------------------------------
# Detect the elbow point using KneeLocator
# ------------------------------------------------------------

kl = KneeLocator(
    list(K),
    distortions,
    curve="convex",
    direction="decreasing"
)

print("KneeLocator selected K:", kl.elbow)

# Plot distortion curve and detected elbow
plt.figure(figsize=(8, 5))
plt.plot(list(K), distortions, 'bx-', label='Distortion')

if kl.elbow is not None:
    plt.axvline(
        x=kl.elbow,
        color='red',
        linestyle='--',
        label=f'Elbow at K={kl.elbow}'
    )

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Distortion')
plt.title('Elbow Method with KneeLocator')
plt.xticks(list(K))
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()


# ------------------------------------------------------------
# Fit the baseline K-Means model
# ------------------------------------------------------------

# Select the number of clusters for baseline K-Means
baseline_k = 4

# Keep the original feature data separate from cluster labels
X = data.copy()

# Initialize baseline K-Means
baseline_kmeans = KMeans(
    n_clusters=baseline_k,
    init='k-means++',
    random_state=SEED,
    n_init=10
)

# Fit the model on the entire dataset
baseline_labels = baseline_kmeans.fit_predict(X)

# Create a separate DataFrame containing the cluster labels
clustered_data = X.copy()
clustered_data['Cluster'] = baseline_labels


# Display cluster distribution in the terminal
print("\nBaseline K-Means Cluster Distribution:")
cluster_counts = (
    clustered_data['Cluster']
    .value_counts()
    .sort_index()
    .rename_axis('Cluster')
    .to_frame('Number of Samples')
)
print(cluster_counts.to_string())

# Display cluster percentages
cluster_distribution = (
    clustered_data['Cluster']
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .rename('Percentage')
    .to_frame()
)

print("\nBaseline K-Means Cluster Percentages:")
print(cluster_distribution.to_string())


# Evaluate the final model on the same 10,000-row evaluation sample
evaluation_indices = sample_data.index

baseline_sample = X.loc[evaluation_indices]
baseline_sample_labels = clustered_data.loc[evaluation_indices, 'Cluster']

baseline_silhouette = silhouette_score(
    baseline_sample,
    baseline_sample_labels
)

baseline_db = davies_bouldin_score(
    baseline_sample,
    baseline_sample_labels
)

print("\nBaseline K-Means Evaluation")
print("---------------------------")
print("Number of clusters:", baseline_k)
print("Distortion:", distortions[baseline_k - 1])
print("Silhouette Score:", baseline_silhouette)
print("Davies-Bouldin Index:", baseline_db)


# Save clustered dataset and model
OUTPUT_DIR = os.getenv("output_kmeansclustering_processing")
ARTIFACTS_DIR = os.getenv("kmeans_artifacts_baseline")

# os.makedirs(ARTIFACTS_DIR, exist_ok=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)
clustered_data.to_csv(
    os.path.join(OUTPUT_DIR, "kmeans_baseline_clustered.csv"),
    index=False
)
joblib.dump(
    baseline_kmeans,
    os.path.join(ARTIFACTS_DIR, "kmeans_baseline.pkl")
)

print("\nClustered dataset and baseline model saved successfully.")
print("Output folder:", OUTPUT_DIR)


# ------------------------------------------------------------
# Visualize clusters using PCA
# ------------------------------------------------------------

# Sample rows for visualization to improve rendering speed
sample_vis_data = clustered_data.sample(
    n=min(10000, len(clustered_data)),
    random_state=42
)

# Separate features and cluster labels
features = sample_vis_data.drop(columns=['Cluster'])
cluster_labels = sample_vis_data['Cluster']

# Apply PCA to reduce the data to two dimensions
pca = PCA(n_components=2, random_state=42)
pca_result = pca.fit_transform(features)

# Create visualization DataFrame
pca_df = pd.DataFrame(
    pca_result,
    columns=['PCA 1', 'PCA 2'],
    index=sample_vis_data.index
)

pca_df['Cluster'] = cluster_labels


# Display explained variance
print("\nPCA 1 explained variance:",
      f"{pca.explained_variance_ratio_[0]:.2%}")

print("PCA 2 explained variance:",
      f"{pca.explained_variance_ratio_[1]:.2%}")

print("Total explained variance:",
      f"{pca.explained_variance_ratio_.sum():.2%}")


# Plot clusters in 2D PCA space
plt.figure(figsize=(10, 8))

sns.scatterplot(
    data=pca_df,
    x='PCA 1',
    y='PCA 2',
    hue='Cluster',
    palette='viridis',
    alpha=0.6,
    edgecolor='none'
)

plt.title('Baseline K-Means Clusters Visualized Using 2D PCA', fontsize=14)
plt.xlabel(
    f"PCA Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)"
)
plt.ylabel(
    f"PCA Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)"
)
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend(title='Cluster')
plt.show()


# ------------------------------------------------------------
# Analyze and plot cluster profiles
# ------------------------------------------------------------

# Calculate the mean value of each feature for each cluster
cluster_profiles = clustered_data.groupby('Cluster').mean(numeric_only=True)

# Display complete cluster profiles in the terminal
print("\nBaseline K-Means Cluster Profiles:")
print(cluster_profiles.to_string())


# Select important features for visualization
key_features = [
    col for col in [
        'LeadTime',
        'Adults',
        'Children',
        'TotalOfSpecialRequests'
    ]
    if col in cluster_profiles.columns
]

# Plot selected feature means across clusters
if key_features:
    plt.figure(figsize=(12, 6))

    cluster_profiles[key_features].plot(
        kind='bar',
        figsize=(12, 6)
    )

    plt.title('Average Standardized Feature Values by Cluster')
    plt.xlabel('Cluster')
    plt.ylabel('Mean Standardized Value')
    plt.xticks(rotation=0)
    plt.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.legend(title='Features')
    plt.show()

else:
    print("Selected numeric features were not found.")


# Heatmap for all cluster profiles
plt.figure(figsize=(14, 8))

sns.heatmap(
    cluster_profiles.T,
    cmap='coolwarm',
    center=0,
    annot=False
)

plt.title('Baseline K-Means Cluster Profiles')
plt.xlabel('Cluster')
plt.ylabel('Feature')
plt.show()


print("\nBaseline K-Means script finished.")
