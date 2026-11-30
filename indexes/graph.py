"""Single-layer Navigable Small World (NSW), written with NumPy and heapq.

M is the number of neighbors selected when inserting a node. Reciprocal edges
can give existing nodes higher degrees (this is NSW, not degree-capped HNSW).
Insertion always links the preceding node, so even very small M yields a
connected graph. No external ANN implementation or exhaustive query fallback.
"""
import heapq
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
    def __init__(self, vectors, M=16, efConstruction=100):
        """Build deterministically from finite N x D vectors (D=384 in lab)."""
        self.M = _integer("M", M, 1)
        self.efConstruction = _integer("efConstruction", efConstruction, 1)
        self.vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if self.vectors.ndim != 2 or self.vectors.shape[1] == 0:
            raise ValueError("vectors must have shape (N, D), D > 0")
        if not np.isfinite(self.vectors).all():
            raise ValueError("vectors must be finite")
        self.n, self.dim = self.vectors.shape
        adjacency = [[] for _ in range(self.n)]
        self.graph = adjacency
        for row in range(1, self.n):
            candidates = self._search(self.vectors[row], max(self.M, self.efConstruction), row)
            # A spanning path prevents disconnected components after insertion.
            selected = [row - 1]
            for neighbor in candidates:
                if neighbor != row - 1 and len(selected) < self.M:
                    selected.append(neighbor)
            for neighbor in selected:
                adjacency[row].append(neighbor)
                adjacency[neighbor].append(row)
        # Compact arrays replace construction-time Python lists for queries.
        self.graph = tuple(np.asarray(neighbors, dtype=np.int32) for neighbors in adjacency)

    def _search(self, query, ef, size):
        if not size:
            return []
        ef = min(ef, size)
        initial = float(self.vectors[0] @ query)
        candidates = [(-initial, 0)]  # best unexplored first
        retained = [(initial, 0)]  # worst retained first; ties prefer small IDs
        visited = {0}
        while candidates:
            negative_score, row = heapq.heappop(candidates)
            score = -negative_score
            if len(retained) >= ef and score < retained[0][0]:
                break
            fresh = [int(i) for i in self.graph[row] if int(i) not in visited]
            visited.update(fresh)
            if not fresh:
                continue
            scores = self.vectors[fresh] @ query
            for neighbor, similarity in zip(fresh, scores):
                similarity = float(similarity)
                item = (similarity, -neighbor)
                if len(retained) < ef or item > retained[0]:
                    heapq.heappush(candidates, (-similarity, neighbor))
                    heapq.heappush(retained, item)
                    if len(retained) > ef:
                        heapq.heappop(retained)
        return [-negative_id for _, negative_id in sorted(retained, reverse=True)]

    def search(self, query, k, efSearch=128):
        """Return unique row IDs by decreasing inner product; ties by row ID."""
        k = _integer("k", k, 0)
        ef = _integer("efSearch", efSearch, 1)
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.dim,) or not np.isfinite(query).all():
            raise ValueError("query must be a finite D-vector")
        k = min(k, self.n)
        if not k:
            return np.empty(0, dtype=np.int64)
        return np.asarray(self._search(query, max(k, ef), self.n)[:k], dtype=np.int64)
