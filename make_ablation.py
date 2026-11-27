import random
from pathlib import Path

from score import evaluate, load_qrels, load_run

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reteco_data" / "track2_recor"
DOMAINS = ["drones", "law", "politics", "medicalsciences"]
SYSTEMS = ["bm25", "dense", "hybrid"]
HISTORY_SYSTEMS = SYSTEMS + ["reranked"]
B, SEED = 10000, 0


def run_path(system, domain, tag, split):
    if system == "bm25":
        return ROOT / "results/baseline/baselines_official/track2_recor" / domain / f"run_{tag}_{split}.trec"
    if system == "dense":
        return ROOT / "results/dense4" / f"{domain}_{tag}_{split}.trec"
    if system == "hybrid":
        return ROOT / "results/hybrid_rrf_k60" / f"{domain}_{tag}_{split}.trec"
    return ROOT / "results/rerank_k50/runs" / f"{domain}_{tag}_{split}.trec"


def collect(tag, splits, systems):
    """Return one topic-count and per-system score sum per conversation."""
    data = {}
    for domain in DOMAINS:
        clusters = {}
        for split in splits:
            qrels = load_qrels(DATA / domain / f"qrels_{split}.txt")
            for i, system in enumerate(systems):
                scores, _ = evaluate(load_run(run_path(system, domain, tag, split)), qrels, 10)
                assert all(topic_id in scores for topic_id in qrels)
                for topic_id, value in scores.items():
                    conv = topic_id.rsplit("_turn_", 1)[0]
                    entry = clusters.setdefault(conv, [0] + [0.0] * len(systems))
                    if i == 0:
                        entry[0] += 1
                    entry[1 + i] += value
        data[domain] = list(clusters.values())
    return data


def means(clusters, systems):
    n_topics = sum(cluster[0] for cluster in clusters)
    return [
        sum(cluster[1 + i] for cluster in clusters) / n_topics
        for i in range(len(systems))
    ]


def interval(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def report(title, tag, splits, systems, comparisons, rng):
    data = collect(tag, splits, systems)
    diffs = {
        name: {domain: [] for domain in DOMAINS + ["MACRO"]}
        for name, _, _ in comparisons
    }

    for _ in range(B):
        macro_diffs = {name: 0.0 for name, _, _ in comparisons}
        for domain in DOMAINS:
            clusters = data[domain]
            sample = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            sampled_means = means(sample, systems)
            for name, left, right in comparisons:
                difference = sampled_means[systems.index(left)] - sampled_means[systems.index(right)]
                diffs[name][domain].append(difference)
                macro_diffs[name] += difference / len(DOMAINS)
        for name, _, _ in comparisons:
            diffs[name]["MACRO"].append(macro_diffs[name])

    print(f"\n=== {title} ({'+'.join(splits)}) ===")
    print(f"{'domain':<16}" + "".join(f"{system:>11}" for system in systems))
    observed_means = {}
    macro_means = [0.0] * len(systems)
    for domain in DOMAINS:
        domain_means = means(data[domain], systems)
        observed_means[domain] = domain_means
        macro_means = [
            total + value / len(DOMAINS)
            for total, value in zip(macro_means, domain_means)
        ]
        print(f"{domain:<16}" + "".join(f"{value:11.4f}" for value in domain_means))
    observed_means["MACRO"] = macro_means
    print(f"{'MACRO':<16}" + "".join(f"{value:11.4f}" for value in macro_means))

    print("\nPaired differences (left minus right), 95% cluster-bootstrap CI")
    print(f"{'domain':<16}" + "".join(f"{name:>38}" for name, _, _ in comparisons))
    for domain in DOMAINS + ["MACRO"]:
        cells = []
        for name, _, _ in comparisons:
            low, high = interval(diffs[name][domain])
            status = "excludes 0" if low > 0 or high < 0 else "contains 0"
            cells.append(f"[{low:+.4f}, {high:+.4f}] {status}")
        print(f"{domain:<16}" + "".join(f"{cell:>38}" for cell in cells))
    return observed_means, diffs


def main():
    print(
        f"Cluster bootstrap: {B} resamples, seed {SEED}, "
        "conversations resampled within each domain"
    )
    # each report starts from a fresh random generator with seed 0
    turn_means, _ = report(
        "TURN ONLY",
        "2a",
        ("train", "dev"),
        SYSTEMS,
        [("dense-bm25", "dense", "bm25"), ("hybrid-dense", "hybrid", "dense")],
        random.Random(SEED),
    )
    history_means, history_diffs = report(
        "+HISTORY",
        "2a_hist",
        ("train", "dev"),
        HISTORY_SYSTEMS,
        [
            ("dense-bm25", "dense", "bm25"),
            ("hybrid-dense", "hybrid", "dense"),
            ("reranked-dense", "reranked", "dense"),
            ("reranked-bm25", "reranked", "bm25"),
        ],
        random.Random(SEED),
    )

    reranked_dense_ci = interval(history_diffs["reranked-dense"]["MACRO"])
    checks = [
        ("history bm25", history_means["MACRO"][0], 0.3072),
        ("history dense", history_means["MACRO"][1], 0.4026),
        ("history hybrid", history_means["MACRO"][2], 0.3777),
        ("history reranked", history_means["MACRO"][3], 0.4812),
        (
            "history reranked minus dense",
            history_means["MACRO"][3] - history_means["MACRO"][1],
            0.0786,
        ),
        ("history reranked-dense CI lower", reranked_dense_ci[0], 0.049),
        ("history reranked-dense CI upper", reranked_dense_ci[1], 0.108),
        ("turn-only bm25", turn_means["MACRO"][0], 0.1331),
        ("turn-only dense", turn_means["MACRO"][1], 0.2777),
        ("turn-only hybrid", turn_means["MACRO"][2], 0.2252),
    ]
    # means must match to 0.0005; CI bounds were rounded to 3 decimals, so allow 0.002
    print("\nSelf-check (tolerance 0.0005; 0.002 for CI bounds)")
    for name, actual, expected in checks:
        tol = 0.002 if "CI" in name else 0.0005
        result = "MATCH" if abs(actual - expected) <= tol else "MISMATCH"
        print(f"{name}: {actual:.4f} expected {expected:.4f} - {result}")


if __name__ == "__main__":
    main()