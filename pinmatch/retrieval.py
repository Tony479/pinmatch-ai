"""The ways PinMatch can score or retrieve items for a user.

Every method returns an (n_users, n_items) block of scores for a batch of users,
so baselines and CLIP retrieval are compared on exactly the same footing.
"""

import faiss
import numpy as np
import scipy.sparse as sp

DAY = 24 * 60 * 60 * 1000


def popularity(window, rows):
    return np.repeat(window.item_counts[None], len(rows), axis=0).astype(np.float32)


def recent_counts(window, days):
    recent = window.history[window.history["timestamp"] >= window.cutoff - days * DAY]
    return np.bincount(recent["item"], minlength=window.n_items).astype(np.float32)


def recent_popularity(window, rows, days=7):
    return np.repeat(recent_counts(window, days)[None], len(rows), axis=0)


def item_similarity(window, shrink=10, neighbours=100):
    """Item-item collaborative filtering: cosine similarity with shrinkage."""
    matrix = window.matrix
    together = (matrix.T @ matrix).tocsr()
    norms = np.sqrt(window.item_counts)
    together.setdiag(0)
    together.eliminate_zeros()
    rows, cols = together.nonzero()
    similarity = sp.csr_matrix((together.data / (norms[rows] * norms[cols] + shrink), (rows, cols)), together.shape)
    for row in range(similarity.shape[0]):  # keep only the strongest neighbours
        lo, hi = similarity.indptr[row], similarity.indptr[row + 1]
        if hi - lo > neighbours:
            values = similarity.data[lo:hi]
            values[values < np.partition(values, -neighbours)[-neighbours]] = 0
    similarity.eliminate_zeros()
    return similarity


def collaborative(window, rows, similarity):
    return np.asarray((window.matrix[window.users[rows]] @ similarity).todense(), dtype=np.float32)


def recency_weights(times, cutoff, half_life_days):
    age = (cutoff - times) / DAY
    weights = 0.5 ** (age / half_life_days)
    return (weights / weights.sum()).astype(np.float32) if weights.sum() > 0 else np.full(len(times), 1 / len(times), np.float32)


def normalise(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def average_taste(window, rows, vectors, half_life_days=14):
    """One vector per user: their history averaged, recent items counting more."""
    tastes = [
        recency_weights(window.seen_times[r], window.cutoff, half_life_days) @ vectors[window.seen[r]] for r in rows
    ]
    return normalise(np.stack(tastes))


def clip_average(window, rows, vectors, half_life_days=14):
    return average_taste(window, rows, vectors, half_life_days) @ vectors.T


def interest_vectors(history_vectors, weights, n_interests):
    """Several vectors per user: spherical k-means over their history."""
    k = min(n_interests, len(history_vectors))
    centres = [history_vectors[np.argmax(weights)]]
    while len(centres) < k:  # start from items far from the centres so far
        closest = np.max(history_vectors @ np.stack(centres).T, axis=1)
        centres.append(history_vectors[np.argmin(closest)])
    centres = np.stack(centres)
    for _ in range(5):
        labels = np.argmax(history_vectors @ centres.T, axis=1)
        for c in range(k):
            if (labels == c).any():
                centres[c] = weights[labels == c] @ history_vectors[labels == c]
        centres = normalise(centres)
    return centres


def clip_interests(window, rows, vectors, half_life_days=14, n_interests=3):
    """Score an item by the user interest it matches best."""
    centres = []
    for r in rows:
        weights = recency_weights(window.seen_times[r], window.cutoff, half_life_days)
        centres.append(interest_vectors(vectors[window.seen[r]], weights, n_interests))
    starts = np.cumsum([0] + [len(c) for c in centres[:-1]])
    return np.maximum.reduceat(np.concatenate(centres) @ vectors.T, starts, axis=0)


def mask(window, rows, scores):
    """Rule out items the user has already seen and items that don't exist yet."""
    scores[:, ~window.available] = -np.inf
    for position, r in enumerate(rows):
        scores[position, window.seen[r]] = -np.inf
    return scores


def top_k(scores, k):
    best = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    return np.take_along_axis(best, order, axis=1)


def build_index(vectors, kind="flat"):
    if kind == "flat":
        index = faiss.IndexFlatIP(vectors.shape[1])
    else:
        index = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
    index.add(vectors)
    return index
