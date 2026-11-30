"""Handwritten spherical k-means IVF-Flat, with full float32 vectors (NO PQ).

Seeded k-means++ initializes centers. Assignment/update uses cosine similarity
and normalized means. Each query probes nprobe nearest centroids and ranks
only those posting-list vectors by exact inner product. nprobe >= nlist gives
an exhaustive result. Corpus vectors are assumed normalized, as in the lab.
"""
import numbers
import numpy as np


def _integer(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(name + " must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(name + " must be >= " + str(minimum))
    return value


class Index:
    def __init__(self, vectors, nlist=64, niter=20, seed=42):
        """Build IVF-Flat. Requested nlist is clamped to N for tiny corpora."""
        requested = _integer("nlist", nlist, 1)
        self.niter = _integer("niter", niter, 1)
        self.seed = _integer("seed", seed, 0)
        self.vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if self.vectors.ndim != 2 or self.vectors.shape[1] == 0:
            raise ValueError("vectors must have shape (N, D), D > 0")
        if not np.isfinite(self.vectors).all():
            raise ValueError("vectors must be finite")
        self.n, self.dim = self.vectors.shape
        self.nlist = min(requested, self.n)
        self.centroids = np.empty((self.nlist, self.dim), dtype=np.float32)
        if not self.n:
            self.lists = tuple()
            return
        rng = np.random.default_rng(self.seed)
        selected = np.zeros(self.n, dtype=bool)
        first = int(rng.integers(self.n))
        closest = np.full(self.n, np.inf, dtype=np.float64)
        for i in range(self.nlist):
            if i:
                weights = np.maximum(closest, 0)
                weights[selected] = 0
                total = weights.sum()
                first = int(rng.choice(self.n, p=weights / total)) if total > 1e-12 else int(np.flatnonzero(~selected)[0])
            selected[first] = True
            self.centroids[i] = self.vectors[first]
            # Squared Euclidean distance is 2(1-cos) on unit vectors.
            closest = np.minimum(closest, 2.0 - 2.0 * (self.vectors @ self.centroids[i]))
        previous = None
        for _ in range(self.niter):
            labels, assigned_scores = self._assign()
            if previous is not None and np.array_equal(previous, labels):
                break
            previous = labels.copy()
            counts = np.bincount(labels, minlength=self.nlist)
            sums = np.zeros_like(self.centroids)
            np.add.at(sums, labels, self.vectors)
            norms = np.linalg.norm(sums, axis=1)
            usable = (counts > 0) & (norms > 1e-12)
            self.centroids[usable] = sums[usable] / norms[usable, None]
            # Reseed empty/cancelling clusters from poorly represented rows.
            bad = np.flatnonzero(~usable)
            if bad.size:
                worst = np.argsort(assigned_scores, kind="stable")[:len(bad)]
                self.centroids[bad] = self.vectors[worst]
        labels, _ = self._assign()
        self.lists = tuple(np.flatnonzero(labels == i).astype(np.int32) for i in range(self.nlist))

    def _assign(self):
        labels = np.empty(self.n, dtype=np.int32)
        best = np.empty(self.n, dtype=np.float32)
        # Bound temporary assignment memory for larger corpora.
        for start in range(0, self.n, 2048):
            stop = min(start + 2048, self.n)
            scores = self.vectors[start:stop] @ self.centroids.T
            rows = np.argmax(scores, axis=1)
            labels[start:stop] = rows
            best[start:stop] = scores[np.arange(stop - start), rows]
        return labels, best

    def search(self, query, k, nprobe=4):
        """Return up to k unique IDs from probed lists, similarity descending."""
        k = _integer("k", k, 0)
        nprobe = _integer("nprobe", nprobe, 1)
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.dim,) or not np.isfinite(query).all():
            raise ValueError("query must be a finite D-vector")
        k = min(k, self.n)
        if not k:
            return np.empty(0, dtype=np.int64)
        centroid_scores = self.centroids @ query
        probes = np.argsort(-centroid_scores, kind="stable")[:min(nprobe, self.nlist)]
        candidates = np.concatenate([self.lists[i] for i in probes])
        scores = self.vectors[candidates] @ query
        order = np.lexsort((candidates, -scores))[:k]
        return candidates[order].astype(np.int64, copy=False)
