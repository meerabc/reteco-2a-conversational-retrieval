import math
import sys
from pathlib import Path

from score import load_qrels, load_run

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reteco_data" / "track2_recor"
DOMAINS = ["drones", "law", "politics", "medicalsciences"]
SYSTEMS = ["bm25", "dense", "hybrid_k60"]
K = int(sys.argv[1]) if len(sys.argv) > 1 else 100

def run_path(system, domain, tag, split):
    if system == "bm25":
        return ROOT / "results/baseline/baselines_official/track2_recor" / domain / f"run_{tag}_{split}.trec"
    if system == "dense":
        return ROOT / "results/dense4" / f"{domain}_{tag}_{split}.trec"
    return ROOT / "results/hybrid_rrf_k60" / f"{domain}_{tag}_{split}.trec"


def ideal_dcg(n):
    return sum(1 / math.log2(i + 1) for i in range(1, n + 1))


def topic_stats(run_file, qrels_file):
    """Per topic: recall@100, actual nDCG@10, oracle nDCG@10 (perfect reordering of the 100)."""
    qrels, run = load_qrels(qrels_file), load_run(run_file)
    recall, actual, oracle = [], [], []
    for topic, relevant in qrels.items():
        ranked = sorted(run.get(topic, []), key=lambda x: (x[1], x[0]), reverse=True)[:K]
        docs = [d for d, _ in ranked]
        found = sum(d in relevant for d in docs)
        ideal = ideal_dcg(min(len(relevant), 10))
        dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(docs[:10]) if d in relevant)
        recall.append(found / len(relevant))
        actual.append(dcg / ideal)
        oracle.append(ideal_dcg(min(found, 10)) / ideal)
    return recall, actual, oracle


def main():
    print("Pooled train+dev; per-domain means, then macro over 4 domains.")
    for tag, name in [("2a", "TURN ONLY"), ("2a_hist", "+HISTORY")]:
        print(f"\n=== {name} ===")
        print(f"{'system':<12} {'domain':<16} {'recall@100':>10} {'nDCG@10':>8} {'oracle@10':>10}")
        for system in SYSTEMS:
            macro = [0.0, 0.0, 0.0]
            for domain in DOMAINS:
                values = [[], [], []]
                for split in ["train", "dev"]:
                    stats = topic_stats(run_path(system, domain, tag, split),
                                        DATA / domain / f"qrels_{split}.txt")
                    for i in range(3):
                        values[i] += stats[i]
                means = [sum(v) / len(v) for v in values]
                macro = [m + x / len(DOMAINS) for m, x in zip(macro, means)]
                print(f"{system:<12} {domain:<16} {means[0]:>10.4f} {means[1]:>8.4f} {means[2]:>10.4f}")
            print(f"{system:<12} {'MACRO':<16} {macro[0]:>10.4f} {macro[1]:>8.4f} {macro[2]:>10.4f}\n")


if __name__ == "__main__":
    main()