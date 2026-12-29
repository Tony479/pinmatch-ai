"""Measure every method.

    python -m pinmatch.evaluate tune    # choose settings on validation
    python -m pinmatch.evaluate test    # final table, run once settings are fixed
"""

import argparse
import itertools
import json
import time

import numpy as np
import torch

from pinmatch import retrieval as rt
from pinmatch.config import CACHE_DIR, RESULTS_DIR
from pinmatch.data import load_window
from pinmatch.ranker import Scorer, rank, train_ranker, training_lists
from pinmatch.metrics import evaluate

SEEDS = (0, 1, 2)
MAIN_METRIC = "ndcg@20"
SAMPLE = 6000  # users for training and tuning; the final test uses everyone
SETTINGS_FILE = RESULTS_DIR / "settings.json"


def report(window, ranked):
    """Metrics for everyone, then again counting only targets that were new or known."""
    result = evaluate(ranked, window.targets)
    for label, wanted in [("new items", window.is_new), ("known items", ~window.is_new)]:
        pairs = [(r, {t for t in targets if wanted[t]}) for r, targets in zip(ranked, window.targets)]
        pairs = [(r, t) for r, t in pairs if t]
        part = evaluate([r for r, _ in pairs], [t for _, t in pairs])
        result[f"recall@20, {label}"] = part["recall@20"]
    return result


def single_stage(scorer):
    ranked = {}
    for _, scores in scorer.batches():
        for name, block in scores.items():
            ranked.setdefault(name, []).extend(rt.top_k(block, 20))
    return {name: report(scorer.window, lists) for name, lists in ranked.items()}


def ranked_report(model, scorer, lists):
    best = rank(model, lists)
    return report(scorer.window, [best[row] for row in range(len(scorer.window.users))])


def show(results):
    columns = list(next(iter(results.values())))
    print("| Method | " + " | ".join(columns) + " |\n|" + "---|" * (len(columns) + 1))
    for name, values in results.items():
        print(f"| {name} | " + " | ".join(f"{values[c]:.4f}" for c in columns) + " |")


def load_vectors():
    return np.load(CACHE_DIR / "clip.npy")


def tune():
    vectors, window = load_vectors(), load_window("validation", SAMPLE)
    print(f"validation: {len(window.users)} users")
    tried = {}
    for half_life, interests in itertools.product([3, 14, 60], [2, 3, 5]):
        ranked = []
        for start in range(0, len(window.users), 128):
            rows = np.arange(start, min(start + 128, len(window.users)))
            block = rt.clip_interests(window, rows, vectors, half_life, interests)
            ranked.extend(rt.top_k(rt.mask(window, rows, block), 20))
        tried[(half_life, interests)] = evaluate(ranked, window.targets)[MAIN_METRIC]
        print(f"half-life {half_life} days, {interests} interests: {tried[(half_life, interests)]:.5f}", flush=True)
    chosen = max(tried, key=tried.get)
    settings = {"half_life_days": chosen[0], "n_interests": chosen[1]}
    RESULTS_DIR.mkdir(exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2))
    print("chosen:", settings)

    scorer, lists, models = fit_rankers(vectors, settings, window)
    results = single_stage(scorer)
    results["Ranker"] = average([ranked_report(m, scorer, lists) for m in models])
    show(results)


def fit_rankers(vectors, settings, validation, images=True):
    fit_lists = training_lists(Scorer(load_window("fit", SAMPLE), vectors, **settings, images=images))
    scorer = Scorer(validation, vectors, **settings, images=images)
    lists = training_lists(scorer)
    found = np.mean([labels.sum() / len(validation.targets[row]) for row, _, _, labels in lists])
    print(f"share of validation targets among the candidates: {found:.3f}")
    models = []
    for seed in SEEDS:
        model, best = train_ranker(fit_lists, lambda m: ranked_report(m, scorer, lists)[MAIN_METRIC], seed)
        print(f"seed {seed}: validation {MAIN_METRIC} {best:.4f}", flush=True)
        models.append(model)
    return scorer, lists, models


def average(reports):
    return {key: float(np.mean([r[key] for r in reports])) for key in reports[0]}


def confidence(window, a, b, rounds=2000):
    """95% interval for the NDCG@20 gain of list set a over b, resampling users."""
    from pinmatch.metrics import ndcg_at_k

    gain = np.array([ndcg_at_k(x, t, 20) - ndcg_at_k(y, t, 20) for x, y, t in zip(a, b, window.targets)])
    rng = np.random.default_rng(0)
    means = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(rounds)]
    return [float(gain.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]


def compare_indexes(vectors, queries):
    """Exact search against HNSW: speed, and how many true neighbours HNSW keeps."""
    import faiss

    faiss.omp_set_num_threads(1)
    exact = rt.build_index(vectors)
    truth = exact.search(queries, 100)[1]
    rows = {}
    for kind in ("flat", "hnsw"):
        index = exact if kind == "flat" else rt.build_index(vectors, kind)
        began = time.perf_counter()
        for query in queries:
            index.search(query[None], 100)
        milliseconds = (time.perf_counter() - began) / len(queries) * 1000
        found = index.search(queries, 100)[1]
        kept = np.mean([len(set(x) & set(y)) / 100 for x, y in zip(truth, found)])
        rows[kind] = {"ms per query": milliseconds, "recall of true top 100": float(kept)}
    return rows


def test():
    settings = json.loads(SETTINGS_FILE.read_text())
    vectors = load_vectors()
    _, _, models = fit_rankers(vectors, settings, load_window("validation", SAMPLE))
    window = load_window("test")
    scorer = Scorer(window, vectors, **settings)
    results = single_stage(scorer)
    strongest = max(results, key=lambda name: results[name][MAIN_METRIC])
    lists = training_lists(scorer)
    runs = [ranked_report(m, scorer, lists) for m in models]
    n = len(window.users)
    best = rank(models[0], lists)
    ranked_lists = [best[r] for r in range(n)]
    del lists

    _, _, blind = fit_rankers(vectors, settings, load_window("validation", SAMPLE), images=False)
    lists = training_lists(Scorer(window, vectors, **settings, images=False))
    results["Ranker without images"] = average([ranked_report(m, scorer, lists) for m in blind])
    del lists
    results["Ranker"] = average(runs)

    baseline = [x for _, s in scorer.batches() for x in rt.top_k(s[strongest], 20)]
    output = {
        "settings": settings,
        "test users": n,
        "test targets": sum(map(len, window.targets)),
        "share of targets that are new items": float(
            sum(window.is_new[list(t)].sum() for t in window.targets) / sum(map(len, window.targets))
        ),
        "results": results,
        "ranker by seed": [r[MAIN_METRIC] for r in runs],
        f"ranker minus {strongest}, {MAIN_METRIC}, with 95% interval": confidence(
            window, ranked_lists, baseline
        ),
        "search": compare_indexes(vectors, rt.average_taste(window, range(min(n, 1000)), vectors, settings["half_life_days"])),
    }
    (RESULTS_DIR / "test_results.json").write_text(json.dumps(output, indent=2))
    torch.save(models[0].state_dict(), RESULTS_DIR / "ranker.pt")
    show(results)
    print(json.dumps({k: v for k, v in output.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "test"])
    {"tune": tune, "test": test}[parser.parse_args().stage]()
