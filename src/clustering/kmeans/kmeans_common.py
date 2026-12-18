import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path):
    if not path:
        raise ValueError("Set INPUT_CSV.")
    df = pd.read_csv(path)
    if df.empty or df.columns.duplicated().any():
        raise ValueError("Input is empty or has duplicate column names.")
    bad = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if bad:
        raise TypeError(f"Non-numeric columns: {bad}")
    if df.isna().any().any():
        raise ValueError("Missing values found.")
    X = df.to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Infinite/non-finite values found.")
    constants = df.columns[df.nunique() <= 1].tolist()
    df = df.drop(columns=constants)
    X = df.to_numpy(dtype=float)
    if X.shape[1] < 2:
        raise ValueError("Need at least two non-constant features.")
    return X, list(df.columns), constants


def split_data(X, seed):
    X_train, X_temp = train_test_split(X, test_size=.30, random_state=seed)
    X_val, X_test = train_test_split(X_temp, test_size=.50, random_state=seed)
    return X_train, X_val, X_test


def scale_data(train, val, test, all_data, enabled):
    if not enabled:
        return train, val, test, all_data, None
    binary = np.array([  #to identify binary columns, finally it will be like this binary[true,false,true,...etc]
        np.isin(np.unique(train[:, j]), [0, 1]).all()
        for j in range(train.shape[1])
    ])
    idx = np.flatnonzero(~binary)
    if not len(idx):
        return train, val, test, all_data, None
    scaler = StandardScaler()
    a, b, c, d = train.copy(), val.copy(), test.copy(), all_data.copy()
    a[:, idx] = scaler.fit_transform(train[:, idx])
    b[:, idx] = scaler.transform(val[:, idx])
    c[:, idx] = scaler.transform(test[:, idx])
    d[:, idx] = scaler.transform(all_data[:, idx])
    return a, b, c, d, scaler


def make_model(k, seed=42, n_init=10, init="k-means++", max_iter=300, tol=1e-4):
    return KMeans(n_clusters=int(k), random_state=seed, n_init=int(n_init),
                  init=init, max_iter=int(max_iter), tol=float(tol),
                  algorithm="lloyd")


def distortion(model, X):
    # Mean squared distance to nearest centroid; this is not total inertia.
    return float(np.mean(np.min(model.transform(X) ** 2, axis=1)))


def metrics(model, X, sample_size, seed):
    labels = model.predict(X)
    if len(np.unique(labels)) < 2:
        sil, dbi = np.nan, np.nan #if the number of clusters is less than 2 then the sil and dbi are nan
    else:
        sil = silhouette_score(X, labels, sample_size=min(sample_size, len(X)), #make sure sil does not add rows
                                random_state=seed)
        dbi = davies_bouldin_score(X, labels)
    return {"silhouette": float(sil), "dbi": float(dbi),
            "distortion": distortion(model, X)}


def elbow_k(ks, values):
    # Geometric elbow estimate; no external KneeLocator dependency.
    x, y = np.asarray(ks, float), np.asarray(values, float)
    if len(x) < 3 or np.ptp(y) == 0:
        return int(x[len(x)//2])
    xn = (x-x.min())/(x.max()-x.min())
    yn = (y-y.min())/(y.max()-y.min())
    return int(x[np.argmax(np.abs(xn+yn-1))])


def vote_for_k(table):
    # One vote each: distortion elbow, best Silhouette, lowest Davies-Bouldin.
    ks = table.k.to_numpy()
    votes = {int(k): 0 for k in ks}
    sil_valid = table.dropna(subset=["val_silhouette"])
    dbi_valid = table.dropna(subset=["val_dbi"])
    middle_k = int(ks[len(ks)//2])
    picks = {
        "distortion_elbow": elbow_k(ks, table.train_distortion.to_numpy()),
        "best_silhouette": (
            int(sil_valid.loc[sil_valid.val_silhouette.idxmax(), "k"])
            if not sil_valid.empty else middle_k
        ),
        "best_dbi": (
            int(dbi_valid.loc[dbi_valid.val_dbi.idxmin(), "k"])
            if not dbi_valid.empty else middle_k
        ),
    }
    for k in picks.values():
        votes[k] += 1
    result = table.copy()
    result["votes"] = result.k.map(votes)
    result["rank_silhouette"] = result.val_silhouette.rank(ascending=False)
    result["rank_dbi"] = result.val_dbi.rank(ascending=True)
    result["rank_distortion"] = result.train_distortion.rank(ascending=True)
    result["average_rank"] = result[
        ["rank_silhouette", "rank_dbi", "rank_distortion"]
    ].mean(axis=1)
    result = result.sort_values(
        ["votes", "average_rank", "k"], ascending=[False, True, True]
    )
    return int(result.iloc[0].k), result.sort_values("k"), picks


def selection_plot(table, selected_k, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, title in zip(
        axes,
        ["train_distortion", "val_silhouette", "val_dbi"],
        ["Training distortion ↓", "Validation Silhouette ↑", "Validation DBI ↓"]
    ):
        ax.plot(table.k, table[col], marker="o")
        ax.axvline(selected_k, linestyle="--", alpha=.7)
        ax.set_xlabel("K")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def final_outputs(X, names, model, out, seed, reference_csv="", exclude=None):
    out.mkdir(parents=True, exist_ok=True)
    graphs = out / "graphs"
    graphs.mkdir(exist_ok=True)
    labels = model.predict(X)
    pd.DataFrame({"row_number": np.arange(len(labels)),
                  "cluster": labels}).to_csv(out/"cluster_assignments.csv", index=False)
    frame = pd.DataFrame(X, columns=names)
    frame["cluster"] = labels
    frame.groupby("cluster").mean().round(4).to_csv(out/"feature_profile.csv")
    counts = pd.Series(labels).value_counts().sort_index()
    sizes = pd.DataFrame({"cluster": counts.index, "rows": counts.values,
                          "percent": (counts.values/len(labels)*100).round(2)})
    sizes.to_csv(out/"cluster_sizes.csv", index=False)

    if reference_csv:
        ref = pd.read_csv(reference_csv)
        if len(ref) != len(labels):
            raise ValueError("REFERENCE_CSV must match feature rows and order.")
        ref = ref.drop(columns=exclude or [], errors="ignore")
        ref["cluster"] = labels
        profiles = []
        for cluster, group in ref.groupby("cluster"):
            for col in ref.columns.drop("cluster"):
                s = group[col].dropna()
                value = (round(float(s.mean()), 4) if pd.api.types.is_numeric_dtype(s)
                         else (str(s.mode().iloc[0]) if len(s) else ""))
                profiles.append({"cluster": int(cluster), "feature": col, "typical_value_or_mean": value})
        pd.DataFrame(profiles).to_csv(out/"reference_profile.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.bar(sizes.cluster.astype(str), sizes.rows)
    plt.xlabel("Cluster"); plt.ylabel("Rows"); plt.title("Cluster sizes")
    plt.tight_layout(); plt.savefig(graphs/"cluster_sizes.png", dpi=160); plt.close()

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), min(5000, len(X)), replace=False))
    projected = PCA(n_components=2).fit_transform(X[idx])
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(projected[:, 0], projected[:, 1], c=labels[idx],
                     s=7, alpha=.55, cmap="tab20")
    plt.colorbar(sc, label="Cluster")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Clusters in 2D PCA")
    plt.tight_layout(); plt.savefig(graphs/"pca_clusters.png", dpi=160); plt.close()
    return sizes


def save_model(path, model, scaler, names):
    joblib.dump({"model": model, "scaler": scaler, "feature_names": names}, path)
