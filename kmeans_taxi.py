"""
K-Means clustering of NYC Yellow Taxi trips.
Dataset: NYC TLC Trip Record Data (Registry of Open Data on AWS).
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["trip_distance", "duration_min", "fare_amount", "tip_amount"]


def load_data(path):
    """Read the trip records from a parquet file into a DataFrame."""
    return pd.read_parquet(path)


def clean_data(df):
    """Validate columns, add trip duration, and remove impossible trips."""
    needed = ["tpep_pickup_datetime", "tpep_dropoff_datetime",
              "trip_distance", "fare_amount", "tip_amount", "payment_type"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    out = df.copy()
    # Trip length in minutes = dropoff time minus pickup time
    out["duration_min"] = (
        out["tpep_dropoff_datetime"] - out["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # Tips are only recorded for card payments (payment_type 1)
    out = out[out["payment_type"] == 1]

    # Drop missing values and impossible trips
    out = out.dropna(subset=FEATURES)
    out = out[
        out["trip_distance"].between(0.1, 100)
        & out["duration_min"].between(1, 180)
        & out["fare_amount"].between(2.5, 500)
        & out["tip_amount"].between(0, 200)
    ]
    return out.reset_index(drop=True)


def scale_features(df):
    """Standardize each feature to mean 0 and standard deviation 1."""
    return StandardScaler().fit_transform(df[FEATURES])


def find_optimal_k(X, k_values=range(2, 9)):
    """Try several k values; return inertia (elbow) and silhouette score for each."""
    results = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X, model.labels_, sample_size=10000, random_state=42)
        results.append({"k": k, "inertia": model.inertia_, "silhouette": sil})
        print(f"k={k} done")
    return pd.DataFrame(results)
def fit_kmeans(X, k):
    """Fit the final K-Means model with k clusters."""
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)


def profile_clusters(df, labels):
    """Average each feature per cluster (original units), plus cluster size."""
    tmp = df[FEATURES].copy()
    tmp["cluster"] = labels
    profile = tmp.groupby("cluster").mean().round(2)
    profile["trips"] = tmp.groupby("cluster").size()
    profile["share_pct"] = (100 * profile["trips"] / len(tmp)).round(1)
    return profile

if __name__ == "__main__":
    df = load_data("yellow_tripdata_2026-01.parquet")
    clean = clean_data(df)
    print("Rows after cleaning:", len(clean))

    # Work on a random sample so the model runs quickly
    sample = clean.sample(100000, random_state=42).reset_index(drop=True)
    X = scale_features(sample)

    K = 4  # chosen from the elbow and silhouette results; try 2 to compare
    model = fit_kmeans(X, K)

    profile = profile_clusters(sample, model.labels_)
    print(profile.to_string())
    profile.to_csv("cluster_profiles.csv")
    # What share of each cluster's trips paid an airport fee?
    airport = sample.assign(cluster=model.labels_).groupby("cluster")["Airport_fee"]
    print((airport.apply(lambda s: (s > 0).mean()) * 100).round(1))
    # Scatter plot of distance vs. fare, coloured by cluster
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(sample["trip_distance"], sample["fare_amount"],
                    c=model.labels_, cmap="tab10", s=5, alpha=0.5)
    ax.set(title="Taxi trip clusters", xlabel="Trip distance (miles)",
           ylabel="Fare ($)")
    ax.legend(*sc.legend_elements(), title="Cluster")
    fig.tight_layout()
    fig.savefig("clusters.png", dpi=150)