"""Checks on a tiny made-up dataset, mainly that no future data leaks in."""

import numpy as np
import pandas as pd
import pytest

from pinmatch import retrieval as rt
from pinmatch.data import WINDOWS, make_window
from pinmatch.ranker import FEATURES, Scorer, training_lists

N_ITEMS = 400


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 4000
    times = np.sort(rng.integers(0, 90 * rt.DAY, n))
    newest = 50 + (N_ITEMS - 50) * times / times.max()  # items appear gradually
    frame = pd.DataFrame({"user": rng.integers(0, 200, n), "item": (rng.random(n) * newest).astype(int), "timestamp": times})
    return frame.drop_duplicates(["user", "item"]).reset_index(drop=True)


@pytest.fixture
def vectors():
    return rt.normalise(np.random.default_rng(1).normal(size=(N_ITEMS, 16)).astype(np.float32))


def test_windows_do_not_overlap():
    ordered = sorted(WINDOWS.values())
    assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))


def test_history_stops_at_the_cutoff(data):
    w = make_window(data, 0.8, 0.9, N_ITEMS)
    assert w.history["timestamp"].max() < w.cutoff
    assert w.matrix.sum() == len(w.history)
    stop = data["timestamp"].quantile(0.9)
    for user, seen, targets in zip(w.users, w.seen, w.targets):
        mine = data[data["user"] == user]
        assert set(seen) == set(mine[mine["timestamp"] < w.cutoff]["item"])
        assert targets == set(mine[(mine["timestamp"] >= w.cutoff) & (mine["timestamp"] < stop)]["item"])


def test_never_recommends_seen_or_future_items(data, vectors):
    w = make_window(data, 0.7, 0.8, N_ITEMS)
    scorer = Scorer(w, vectors)
    for rows, scores in scorer.batches():
        chosen = scorer.candidates(scores)
        assert not chosen[:, ~w.available].any()
        for position, row in enumerate(rows):
            assert not chosen[position, w.seen[row]].any()
            for s in scores.values():
                assert not np.isin(rt.top_k(s, 10)[position], w.seen[row]).any()


def test_collaborative_filtering_cannot_score_new_items(data, vectors):
    w = make_window(data, 0.8, 0.9, N_ITEMS)
    assert w.is_new.any()
    rows = np.arange(len(w.users))
    assert rt.collaborative(w, rows, rt.item_similarity(w))[:, w.is_new].max() == 0


def test_features_are_finite_and_labels_match(data, vectors):
    w = make_window(data, 0.7, 0.8, N_ITEMS)
    for row, items, x, labels in training_lists(Scorer(w, vectors)):
        assert x.shape == (len(items), len(FEATURES)) and np.isfinite(x).all()
        assert set(items[labels]) <= w.targets[row]


def test_interests_separate_two_clear_groups():
    a, b = np.eye(8, dtype=np.float32)[:2]
    history = np.stack([a, a, b, b])
    centres = rt.interest_vectors(history, np.full(4, 0.25, np.float32), 2)
    assert sorted((centres @ a).round().tolist()) == [0, 1]


def test_hnsw_mostly_agrees_with_exact_search(vectors):
    exact = rt.build_index(vectors).search(vectors[:50], 10)[1]
    approximate = rt.build_index(vectors, "hnsw").search(vectors[:50], 10)[1]
    assert np.mean([len(set(x) & set(y)) / 10 for x, y in zip(exact, approximate)]) > 0.9
