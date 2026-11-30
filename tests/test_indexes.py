"""Synthetic algorithm and API checks; no corpus rankings hard-coded."""
import unittest
import numpy as np
from indexes.graph import Index as Graph
from indexes.cluster import Index as Cluster


def normalized(rng, n, d=384):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(2026104511)
        cls.x = normalized(cls.rng, 160)
        cls.queries = normalized(cls.rng, 12)
        cls.graph = Graph(cls.x, M=12, efConstruction=48)
        cls.cluster = Cluster(cls.x, nlist=12, niter=12)

    def assert_contract(self, index, query, **params):
        ids = index.search(query, 10, **params)
        self.assertEqual(ids.ndim, 1)
        self.assertTrue(np.issubdtype(ids.dtype, np.integer))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(np.all((ids >= 0) & (ids < len(self.x))))
        scores = self.x[ids] @ query
        self.assertTrue(np.all(scores[:-1] >= scores[1:] - 2e-7))

    def test_contract(self):
        for query in self.queries:
            self.assert_contract(self.graph, query)
            self.assert_contract(self.cluster, query)

    def test_ivf_full_probe_matches_exact(self):
        for query in self.queries:
            exact = np.argsort(-(self.x @ query), kind="stable")[:20]
            np.testing.assert_array_equal(self.cluster.search(query, 20, nprobe=999), exact)

    def test_graph_connected(self):
        reached, pending = {0}, [0]
        while pending:
            for row in self.graph.graph[pending.pop()]:
                row = int(row)
                if row not in reached:
                    reached.add(row)
                    pending.append(row)
        self.assertEqual(len(reached), len(self.x))
        for row, neighbors in enumerate(self.graph.graph):
            self.assertEqual(len(neighbors), len(set(neighbors)))
            self.assertNotIn(row, neighbors)
            for neighbor in neighbors:
                self.assertIn(row, self.graph.graph[neighbor])

    def test_graph_full_width_matches_exact(self):
        for query in self.queries:
            exact = np.argsort(-(self.x @ query), kind="stable")[:20]
            np.testing.assert_array_equal(self.graph.search(query, 20, efSearch=len(self.x)), exact)

    def test_graph_approximate_recall(self):
        recalls = []
        for query in self.queries:
            exact = set(np.argsort(-(self.x @ query))[:10])
            recalls.append(len(exact.intersection(self.graph.search(query, 10, efSearch=48))) / 10)
        self.assertGreaterEqual(np.mean(recalls), 0.9)

    def test_clustered_synthetic_recall(self):
        rng = np.random.default_rng(11)
        centers = normalized(rng, 8)
        x = np.repeat(centers, 30, axis=0) + rng.normal(0, 0.015, (240, 384)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        index = Cluster(x, nlist=8, niter=20, seed=11)
        recall = []
        for query in centers:
            exact = set(np.argsort(-(x @ query))[:10])
            recall.append(len(exact.intersection(index.search(query, 10, nprobe=2))) / 10)
        self.assertGreaterEqual(np.mean(recall), 0.9)

    def test_reproducibility(self):
        graph = Graph(self.x, M=12, efConstruction=48)
        cluster = Cluster(self.x, nlist=12, niter=12)
        for a, b in zip(graph.graph, self.graph.graph):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(cluster.centroids, self.cluster.centroids)
        for a, b in zip(cluster.lists, self.cluster.lists):
            np.testing.assert_array_equal(a, b)

    def test_empty_zero_and_large_k(self):
        for cls in (Graph, Cluster):
            empty = cls(np.empty((0, 384), dtype=np.float32))
            self.assertEqual(len(empty.search(self.queries[0], 10)), 0)
            singleton = cls(self.x[:1])
            self.assertEqual(len(singleton.search(self.queries[0], 0)), 0)
            np.testing.assert_array_equal(singleton.search(self.queries[0], 99), [0])
        self.assertEqual(len(self.graph.search(self.queries[0], 999)), len(self.x))
        self.assertEqual(len(self.cluster.search(self.queries[0], 999, nprobe=999)), len(self.x))

    def test_ties_and_degenerate_clusters(self):
        x = np.zeros((20, 384), dtype=np.float32)
        x[:, 0] = 1
        for index, params in ((Graph(x, M=1), {"efSearch": 20}), (Cluster(x, nlist=8), {"nprobe": 8})):
            np.testing.assert_array_equal(index.search(x[0], 10, **params), np.arange(10))

    def test_invalid_parameters(self):
        for cls, params in ((Graph, {"M": 0}), (Graph, {"M": True}),
                            (Graph, {"efConstruction": 1.5}), (Cluster, {"nlist": 0}),
                            (Cluster, {"niter": 0}), (Cluster, {"seed": -1})):
            with self.assertRaises(ValueError):
                cls(self.x, **params)
        for cls in (Graph, Cluster):
            for x in (np.ones(384), np.empty((1, 0)), np.full((2, 384), np.nan)):
                with self.assertRaises(ValueError):
                    cls(x)
        for index in (self.graph, self.cluster):
            for k in (-1, 1.5, True):
                with self.assertRaises(ValueError):
                    index.search(self.queries[0], k)
            for q in (np.zeros(383), np.zeros((1, 384)), np.full(384, np.inf)):
                with self.assertRaises(ValueError):
                    index.search(q, 10)
        for index, params in ((self.graph, {"efSearch": 0}), (self.cluster, {"nprobe": 0})):
            with self.assertRaises(ValueError):
                index.search(self.queries[0], 10, **params)


if __name__ == "__main__":
    unittest.main()
