"""Unit tests for kmeans_taxi.py. Run with:  python -m unittest -v"""
import unittest

import numpy as np
import pandas as pd

import kmeans_taxi as kt


def make_trips(n_per_group=100, seed=0):
    """Fake trips in 3 obvious groups: short, medium and long."""
    rng = np.random.default_rng(seed)
    groups = [(1.0, 6, 8, 1), (6.0, 25, 25, 5), (18.0, 50, 60, 12)]  # miles, min, fare, tip
    rows = []
    start = pd.Timestamp("2026-01-05 08:00")
    for dist, mins, fare, tip in groups:
        for _ in range(n_per_group):
            m = max(2, rng.normal(mins, 0.5))
            rows.append({
                "tpep_pickup_datetime": start,
                "tpep_dropoff_datetime": start + pd.Timedelta(minutes=float(m)),
                "trip_distance": max(0.2, rng.normal(dist, 0.2)),
                "fare_amount": max(3, rng.normal(fare, 0.5)),
                "tip_amount": max(0, rng.normal(tip, 0.2)),
                "payment_type": 1,
            })
    return pd.DataFrame(rows)


class TestLoadData(unittest.TestCase):
    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            kt.load_data("this_file_does_not_exist.parquet")


class TestCleanData(unittest.TestCase):
    def test_adds_duration_column(self):
        out = kt.clean_data(make_trips(10))
        self.assertIn("duration_min", out.columns)
        self.assertEqual(len(out), 30)  # all good rows kept

    def test_removes_bad_rows(self):
        df = make_trips(10)
        df.loc[0, "trip_distance"] = 0        # zero-mile trip
        df.loc[1, "fare_amount"] = -5         # negative fare
        df.loc[2, "tip_amount"] = np.nan      # missing tip
        df.loc[3, "payment_type"] = 2         # cash trip
        self.assertEqual(len(kt.clean_data(df)), 26)

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            kt.clean_data(make_trips(5).drop(columns=["fare_amount"]))


class TestScaling(unittest.TestCase):
    def test_mean_zero_std_one(self):
        X = kt.scale_features(kt.clean_data(make_trips(50)))
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-9)


class TestClustering(unittest.TestCase):
    def setUp(self):
        self.df = kt.clean_data(make_trips(100))
        self.X = kt.scale_features(self.df)

    def test_finds_three_clusters(self):
        labels = kt.fit_kmeans(self.X, 3).labels_
        self.assertEqual(len(set(labels)), 3)
        for i in range(3):  # each block of 100 trips lands in one cluster
            self.assertEqual(len(set(labels[i * 100:(i + 1) * 100])), 1)

    def test_same_result_every_run(self):
        a = kt.fit_kmeans(self.X, 3).labels_
        b = kt.fit_kmeans(self.X, 3).labels_
        np.testing.assert_array_equal(a, b)

    def test_silhouette_prefers_three(self):
        table = kt.find_optimal_k(self.X, k_values=range(2, 6))
        best = int(table.loc[table["silhouette"].idxmax(), "k"])
        self.assertEqual(best, 3)

    def test_profile_sizes_add_up(self):
        labels = kt.fit_kmeans(self.X, 3).labels_
        profile = kt.profile_clusters(self.df, labels)
        self.assertEqual(profile["trips"].sum(), len(self.df))
        self.assertEqual(len(profile), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)