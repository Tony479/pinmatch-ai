"""Second stage: a small neural network that reorders retrieved candidates.

Retrieval is cheap but each method sees one signal. The ranker looks at all of
them at once for a few hundred candidates and learns how to trade them off.
"""

import numpy as np
import torch
from torch import nn

from pinmatch import retrieval as rt

FEATURES = [
    "similarity to average taste",
    "similarity to closest interest",
    "similarity to last item",
    "collaborative score",
    "log popularity",
    "log popularity, last 7 days",
    "log popularity, last 2 days",
    "is a new item",
    "log history length",
]


class Scorer:
    """Computes every retrieval score for a window, then candidates and features."""

    def __init__(self, window, vectors, half_life_days=14, n_interests=3, images=True):
        self.window, self.vectors, self.images = window, vectors, images
        self.half_life_days, self.n_interests = half_life_days, n_interests
        self.similarity = rt.item_similarity(window)
        self.week = rt.recent_counts(window, 7)
        self.days2 = rt.recent_counts(window, 2)

    def methods(self, rows):
        w, v = self.window, self.vectors
        scores = {
            "Popularity": rt.popularity(w, rows),
            "Popularity, last 7 days": np.repeat(self.week[None], len(rows), axis=0),
            "Collaborative filtering": rt.collaborative(w, rows, self.similarity),
            "CLIP, one taste vector": rt.clip_average(w, rows, v, self.half_life_days),
            "CLIP, several interests": rt.clip_interests(w, rows, v, self.half_life_days, self.n_interests),
        }
        fresh = np.random.default_rng(rows[0]).random((len(rows), w.n_items), dtype=np.float32)
        scores["Random new items"] = np.where(w.is_new, fresh, fresh - 10)
        closest = scores["CLIP, several interests"]
        scores["CLIP, new items only"] = np.where(w.is_new, closest, closest - 10)
        return {name: rt.mask(w, rows, s) for name, s in scores.items()}

    def candidates(self, scores, per_source=100):
        """Union of each source's best items, as one boolean row per user."""
        sources = ["Popularity, last 7 days", "Collaborative filtering", "Random new items"]
        if self.images:
            sources[2:] = ["CLIP, one taste vector", "CLIP, several interests", "CLIP, new items only"]
        chosen = np.zeros_like(scores[sources[0]], dtype=bool)
        for name in sources:
            np.put_along_axis(chosen, rt.top_k(scores[name], per_source), True, axis=1)
        return chosen & np.isfinite(scores[sources[0]])

    def features(self, row, position, items, scores):
        w = self.window
        last = self.vectors[w.seen[row][-1]]
        columns = [
            scores["CLIP, one taste vector"][position, items],
            scores["CLIP, several interests"][position, items],
            self.vectors[items] @ last,
            np.log1p(100 * scores["Collaborative filtering"][position, items]),
            np.log1p(w.item_counts[items]),
            np.log1p(self.week[items]),
            np.log1p(self.days2[items]),
            w.is_new[items],
            np.full(len(items), np.log(len(w.seen[row]))),
        ]
        block = np.stack(columns, axis=1).astype(np.float32)
        if not self.images:  # for the ablation: hide the three similarity columns
            block[:, :3] = 0
        return block

    def batches(self, size=128):
        for start in range(0, len(self.window.users), size):
            rows = np.arange(start, min(start + size, len(self.window.users)))
            yield rows, self.methods(rows)


def training_lists(scorer):
    """One (items, features, labels) list per user whose candidates contain a hit."""
    lists = []
    for rows, scores in scorer.batches():
        chosen = scorer.candidates(scores)
        for position, row in enumerate(rows):
            items = np.flatnonzero(chosen[position]).astype(np.int32)
            labels = np.isin(items, list(scorer.window.targets[row]))
            lists.append((row, items, scorer.features(row, position, items, scores), labels))
    return lists


class Ranker(nn.Module):
    def __init__(self, hidden=32, dropout=0.1):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("std", torch.ones(len(FEATURES)))
        self.net = nn.Sequential(
            nn.Linear(len(FEATURES), hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1),
        )

    def forward(self, features):
        return self.net((features - self.mean) / self.std).squeeze(-1)


def rank(model, lists, k=20):
    """Return {row: best k items} for lists from `training_lists`."""
    model.eval()
    with torch.inference_mode():
        return {
            row: items[np.argsort(-model(torch.from_numpy(x)).numpy(), kind="stable")[:k]] for row, items, x, _ in lists
        }


def train_ranker(lists, validate, seed, epochs=40, patience=6, lr=2e-3):
    """Train with a softmax loss over each user's candidates.

    `validate(model)` returns the validation score; the best epoch is kept.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    usable = [(torch.from_numpy(x), torch.from_numpy(y)) for _, _, x, y in lists if y.any()]
    model = Ranker()
    everything = torch.cat([x for x, _ in usable])
    model.mean.copy_(everything.mean(0))
    model.std.copy_(everything.std(0).clamp_min(1e-6))
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    best, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(usable))
        for start in range(0, len(order), 32):
            losses = []
            for i in order[start : start + 32]:
                x, y = usable[i]
                losses.append(-torch.log_softmax(model(x), dim=0)[y].mean())
            optimiser.zero_grad()
            torch.stack(losses).mean().backward()
            optimiser.step()
        score = validate(model)
        if score > best:
            best, stale = score, 0
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale == patience:
                break
    model.load_state_dict(best_state)
    return model, best
