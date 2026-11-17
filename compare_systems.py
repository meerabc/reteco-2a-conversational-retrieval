import random
import sys
from pathlib import Path

from score import evaluate, load_qrels, load_run

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reteco_data" / "track2_recor"
K = sys.argv[1] if len(sys.argv) > 1 else "60"
DOMAINS = ["drones", "law", "politics", "medicalsciences"]
SYSTEMS = ["bm25", "dense", "hybrid"]
B, SEED = 10000, 0


def run_path(system, domain, tag, split):
    if system == "bm25":
        return ROOT / "results/baseline/baselines_official/track2_recor" / domain / f"run_{tag}_{split}.trec"
    if system == "dense":
        return ROOT / "results/dense4" / f"{domain}_{tag}_{split}.trec"
    return ROOT / f"results/hybrid_rrf_k{K}" / f"{domain}_{tag}_{split}.trec"


def collect(tag, splits):
    """{domain: [[n_turns, sum_bm25, sum_dense, sum_hybrid], ...]} one entry per conversation."""
    data = {}
    for domain in DOMAINS:
        clusters = {}
        for split in splits:
            qrels = load_qrels(DATA / domain / f"qrels_{split}.txt")
            for i, system in enumerate(SYSTEMS):
                scores, _ = evaluate(load_run(run_path(system, domain, tag, split)), qrels, 10)
                assert all(t in scores for t in qrels)
                for topic_id, value in scores.items():
                    conv = topic_id.rsplit("_turn_", 1)[0]
                    entry = clusters.setdefault(conv, [0, 0.0, 0.0, 0.0])
                    if i == 0:
                        entry[0] += 1
                    entry[1 + i] += value
        data[domain] = list(clusters.values())
    return data


def means(clusters):
    n = sum(c[0] for c in clusters)
    return [sum(c[1 + i] for c in clusters) / n for i in range(3)]


def interval(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def report(title, tag, splits, rng):
    data = collect(tag, splits)
    # paired differences: hybrid-dense and hybrid-bm25 on the same resampled conversations
    diffs = {name: {d: [] for d in DOMAINS + ["MACRO"]} for name in ("hyb-dense", "hyb-bm25")}
    for _ in range(B):
        macro = [0.0, 0.0]
        for d in DOMAINS:
            cl = data[d]
            m = means([cl[rng.randrange(len(cl))] for _ in cl])
            for j, (name, diff) in enumerate((("hyb-dense", m[2] - m[1]), ("hyb-bm25", m[2] - m[0]))):
                diffs[name][d].append(diff)
                macro[j] += diff / len(DOMAINS)
        diffs["hyb-dense"]["MACRO"].append(macro[0])
        diffs["hyb-bm25"]["MACRO"].append(macro[1])

    print(f"\n=== {title} ({'+'.join(splits)}), RRF k={K} ===")
    print(f"{'domain':<16} {'bm25':>7} {'dense':>7} {'hybrid':>7}   hybrid-dense [95% CI]          hybrid-bm25 [95% CI]")
    macro_means = [0.0, 0.0, 0.0]
    for d in DOMAINS + ["MACRO"]:
        if d != "MACRO":
            m = means(data[d])
            macro_means = [a + b / len(DOMAINS) for a, b in zip(macro_means, m)]
        else:
            m = macro_means
        parts = []
        for name, idx in (("hyb-dense", 1), ("hyb-bm25", 0)):
            lo, hi = interval(diffs[name][d])
            flag = "*" if lo > 0 or hi < 0 else " "
            parts.append(f"{m[2] - m[idx]:+.4f} [{lo:+.4f},{hi:+.4f}]{flag}")
        print(f"{d:<16} {m[0]:7.4f} {m[1]:7.4f} {m[2]:7.4f}   {parts[0]:<30} {parts[1]}")
    print("(* = interval excludes 0)")


def main():
    rng = random.Random(SEED)
    print(f"Cluster bootstrap: {B} resamples, seed {SEED}, conversations resampled within each domain")
    for splits in [("train", "dev"), ("dev",)]:
        report("TURN ONLY", "2a", splits, rng)
        report("+HISTORY", "2a_hist", splits, rng)


if __name__ == "__main__":
    main()