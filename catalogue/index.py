"""A nearest-neighbour image index over L2-normalised descriptors."""

import numpy as np


class Index:
    def __init__(self, vectors, labels, filenames=None):
        self.vectors = np.ascontiguousarray(vectors.astype(np.float32))
        self.labels = np.asarray(labels)
        self.filenames = filenames or [str(i) for i in range(len(labels))]

    def search(self, queries, k=10):
        """Top-k catalogue entries per query, by cosine similarity."""
        queries = np.ascontiguousarray(queries.astype(np.float32))
        scores = queries @ self.vectors.T
        order = np.argsort(-scores, axis=1)[:, :k]
        return order, np.take_along_axis(scores, order, axis=1)
