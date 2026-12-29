"""Load MicroLens-50K and split it by calendar time.

Everything before a cutoff is history; everything in the window after it is what
the recommender has to predict. No user's future, and no other user's future,
reaches the models. There are three windows, each one later than the last:

    fit         trains the ranking model
    validation  picks settings
    test        used once, for the final table
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pinmatch.config import RAW_DIR, SEED

# Share of all interactions that happened before each window starts and ends.
WINDOWS = {"fit": (0.70, 0.80), "validation": (0.80, 0.90), "test": (0.90, 1.00)}
MIN_HISTORY = 3


@dataclass
class Window:
    """One prediction task: histories up to `cutoff`, and what came after it."""

    cutoff: int
    n_items: int
    history: pd.DataFrame  # every interaction before the cutoff, oldest first
    users: np.ndarray  # users to evaluate
    seen: list  # per evaluated user, item ids oldest first
    seen_times: list
    targets: list  # per evaluated user, set of items they went on to interact with
    matrix: sp.csr_matrix  # all users x items, history only
    available: np.ndarray  # items that had appeared by the end of the window

    @property
    def is_new(self):
        """Available items with no interactions yet at the cutoff."""
        return self.available & (self.item_counts == 0)

    @property
    def item_counts(self):
        return np.asarray(self.matrix.sum(axis=0)).ravel()


def load_interactions(path=RAW_DIR / "MicroLens-50k_pairs.csv"):
    """Return interactions with item ids renumbered from 0, and the original ids."""
    data = pd.read_csv(path).drop_duplicates(["user", "item"])
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    original_ids = np.sort(data["item"].unique())
    data["item"] = np.searchsorted(original_ids, data["item"])
    data["user"] = data["user"].astype("category").cat.codes.astype(int)
    return data, original_ids


def make_window(data, start, end, n_items, max_users=None):
    begin, stop = data["timestamp"].quantile([start, end])
    history = data[data["timestamp"] < begin]
    after = data["timestamp"] >= begin
    future = data[after & (data["timestamp"] <= stop if end == 1 else data["timestamp"] < stop)]

    lengths = history.groupby("user").size()
    eligible = lengths.index[lengths >= MIN_HISTORY]
    targets = future[future["user"].isin(eligible)].groupby("user")["item"].agg(set)
    if max_users and len(targets) > max_users:
        targets = targets.sample(max_users, random_state=SEED).sort_index()
    users = targets.index.to_numpy()
    past = history[history["user"].isin(users)].groupby("user")
    matrix = sp.csr_matrix(
        (np.ones(len(history), dtype=np.float32), (history["user"], history["item"])),
        shape=(data["user"].max() + 1, n_items),
    )
    # Items that only show up later must not be recommended, or counted as misses.
    available = np.zeros(n_items, dtype=bool)
    available[history["item"].unique()] = True
    available[future["item"].unique()] = True
    return Window(
        cutoff=int(begin),
        n_items=n_items,
        history=history,
        users=users,
        seen=[np.array(x) for x in past["item"].agg(list).loc[users]],
        seen_times=[np.array(x) for x in past["timestamp"].agg(list).loc[users]],
        targets=targets.tolist(),
        matrix=matrix,
        available=available,
    )


def load_window(name, max_users=None):
    """`max_users` samples the users to predict for; histories always use everyone."""
    data, original_ids = load_interactions()
    return make_window(data, *WINDOWS[name], n_items=len(original_ids), max_users=max_users)
