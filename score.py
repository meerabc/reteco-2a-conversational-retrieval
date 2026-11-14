import argparse
import math
from pathlib import Path


def load_qrels(path):
    qrels = {}
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            topic_id, _, doc_id, relevance = line.split()
            if int(relevance) > 0:
                qrels.setdefault(topic_id, set()).add(doc_id)
            else:
                qrels.setdefault(topic_id, set())
    return qrels


def load_run(path):
    run = {}
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            topic_id, _, doc_id, _, score, _ = line.split()
            run.setdefault(topic_id, []).append((doc_id, float(score)))
    return run


def ndcg_at_k(ranked_doc_ids, relevant_set, k=10):
    if not relevant_set:
        return 0.0

    dcg = sum(
        int(doc_id in relevant_set) / math.log2(position + 1)
        for position, doc_id in enumerate(ranked_doc_ids[:k], start=1)
    )
    ideal_relevant = min(len(relevant_set), k)
    idcg = sum(
        1 / math.log2(position + 1)
        for position in range(1, ideal_relevant + 1)
    )
    return dcg / idcg


def evaluate(run, qrels, k=10):
    scores = {}
    for topic_id, relevant_set in qrels.items():
        ranked_documents = sorted(
            run.get(topic_id, []),
            key=lambda item: (item[1], item[0]),
            reverse=True,
        )
        scores[topic_id] = ndcg_at_k(
            [doc_id for doc_id, _ in ranked_documents],
            relevant_set,
            k,
        )

    mean = sum(scores.values()) / len(scores) if scores else 0.0
    return scores, mean


def main():
    parser = argparse.ArgumentParser(description="Compute nDCG for a TREC run.")
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    run = load_run(args.run)
    _, mean = evaluate(run, qrels, args.k)
    missing = sum(topic_id not in run for topic_id in qrels)

    print(f"topics: {len(qrels)}")
    print(f"topics missing from run: {missing}")
    print(f"mean nDCG@{args.k}: {mean:.4f}")


if __name__ == "__main__":
    main()
