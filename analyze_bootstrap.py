import random
from pathlib import Path

from score import evaluate, load_qrels, load_run

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reteco_data" / "track2_recor"
BM25_DIR = ROOT / "results" / "baseline" / "baselines_official" / "track2_recor"
DENSE_DIR = ROOT / "results" / "dense4"
DOMAINS = ["drones", "law", "politics", "medicalsciences"]
B = 10000      # number of bootstrap resamples
SEED = 0       # fixed seed so the result is reproducible


def per_turn_scores(run_path, qrels_path):
    scores, _ = evaluate(load_run(run_path), load_qrels(qrels_path), 10)
    return scores


def collect(tag, splits):
    """Returns {domain: [[n_turns, sum_dense, sum_bm25], ...]}, one entry per conversation."""
    data = {}
    for domain in DOMAINS:
        clusters = {}
        for split in splits:
            qrels_path = DATA / domain / f"qrels_{split}.txt"
            dense = per_turn_scores(DENSE_DIR / f"{domain}_{tag}_{split}.trec", qrels_path)
            bm25 = per_turn_scores(BM25_DIR / domain / f"run_{tag}_{split}.trec", qrels_path)
            for topic_id in dense:
                conv_id = topic_id.rsplit("_turn_", 1)[0]   # conversation = cluster
                entry = clusters.setdefault(conv_id, [0, 0.0, 0.0])
                entry[0] += 1
                entry[1] += dense[topic_id]
                entry[2] += bm25[topic_id]
        data[domain] = list(clusters.values())
    return data


def domain_means(clusters):
    turns = sum(c[0] for c in clusters)
    return sum(c[1] for c in clusters) / turns, sum(c[2] for c in clusters) / turns


def bootstrap(data, rng):
    diffs = {d: [] for d in DOMAINS}
    diffs["MACRO"] = []
    for _ in range(B):
        macro_diff = 0.0
        for domain in DOMAINS:
            clusters = data[domain]
            sample = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            dense_mean, bm25_mean = domain_means(sample)
            diffs[domain].append(dense_mean - bm25_mean)
            macro_diff += (dense_mean - bm25_mean) / len(DOMAINS)
        diffs["MACRO"].append(macro_diff)
    return diffs


def interval(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def report(title, tag, splits, rng):
    data = collect(tag, splits)
    diffs = bootstrap(data, rng)
    print(f"\n=== {title} ({'+'.join(splits)}) ===")
    print(f"{'domain':<16} {'conv':>4} {'turns':>5} {'dense':>7} {'bm25':>7} {'diff':>7}   95% CI of diff")
    macro_dense = macro_bm25 = 0.0
    for domain in DOMAINS:
        dense_mean, bm25_mean = domain_means(data[domain])
        macro_dense += dense_mean / len(DOMAINS)
        macro_bm25 += bm25_mean / len(DOMAINS)
        lo, hi = interval(diffs[domain])
        flag = "excludes 0" if lo > 0 or hi < 0 else "contains 0"
        turns = sum(c[0] for c in data[domain])
        print(f"{domain:<16} {len(data[domain]):>4} {turns:>5} {dense_mean:>7.4f} {bm25_mean:>7.4f} "
              f"{dense_mean - bm25_mean:>+7.4f}   [{lo:+.4f}, {hi:+.4f}] {flag}")
    lo, hi = interval(diffs["MACRO"])
    flag = "excludes 0" if lo > 0 or hi < 0 else "contains 0"
    print(f"{'MACRO':<16} {'':>4} {'':>5} {macro_dense:>7.4f} {macro_bm25:>7.4f} "
          f"{macro_dense - macro_bm25:>+7.4f}   [{lo:+.4f}, {hi:+.4f}] {flag}")


def main():
    rng = random.Random(SEED)
    print(f"Cluster bootstrap: {B} resamples, seed {SEED}, resampling conversations within each domain")
    for splits in [("train", "dev"), ("dev",)]:
        report("TURN ONLY", "2a", splits, rng)
        report("+HISTORY", "2a_hist", splits, rng)


if __name__ == "__main__":
    main()