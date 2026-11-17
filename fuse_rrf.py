import argparse
from pathlib import Path


DOMAINS = ["drones", "law", "politics", "medicalsciences"]
SPLITS = ["train", "dev"]
TAGS = ["2a", "2a_hist"]
LIMIT = 100
RUN_NAME = "rrf_bm25_dense"


def load_run(path):
    topics = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(f"{path}: line {line_number + 1} is not valid TREC format")
            topic_id, _, doc_id, _, score, _ = fields
            topics.setdefault(topic_id, []).append(
                (doc_id, float(score), line_number)
            )
    ranked = {}
    for topic_id, documents in topics.items():
        documents.sort(key=lambda item: (-item[1], item[2]))
        ranked[topic_id] = {}
        for position, (doc_id, _, _) in enumerate(documents, start=1):
            if position > LIMIT:
                break
            ranked[topic_id].setdefault(doc_id, position)
    return ranked


def fuse_topic(bm25_documents, dense_documents, k):
    scores = {}
    positions = {}
    for documents, system in ((bm25_documents, "bm25"), (dense_documents, "dense")):
        for doc_id, position in documents.items():
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + position)
            positions.setdefault(doc_id, {})[system] = position

    discovery_order = {doc_id: index for index, doc_id in enumerate(scores)}
    ordered = sorted(
        scores,
        key=lambda doc_id: (
            -scores[doc_id],
            positions[doc_id].get("dense", LIMIT + 1),
            positions[doc_id].get("bm25", LIMIT + 1),
            discovery_order[doc_id],
        ),
    )
    return [(doc_id, scores[doc_id]) for doc_id in ordered[:LIMIT]]


def format_scores(documents):
    formatted = []
    previous = None
    for position, (doc_id, score) in enumerate(documents, start=1):
        adjusted = score - position * 1e-9
        text = f"{adjusted:.12f}"
        if previous is not None and float(text) >= previous:
            adjusted = previous - 1e-12
            text = f"{adjusted:.12f}"
        previous = float(text)
        formatted.append((doc_id, text))
    return formatted


def main():
    parser = argparse.ArgumentParser(description="Fuse BM25 and dense TREC runs with RRF.")
    parser.add_argument("--k", type=int, default=60, help="RRF constant (default: 60)")
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be a positive integer")

    project_root = Path(__file__).resolve().parent
    output_directory = project_root / f"results/hybrid_rrf_k{args.k}"
    output_directory.mkdir(parents=True, exist_ok=True)

    for domain in DOMAINS:
        for tag in TAGS:
            for split in SPLITS:
                bm25_path = (
                    project_root
                    / "results/baseline/baselines_official/track2_recor"
                    / domain
                    / f"run_{tag}_{split}.trec"
                )
                dense_path = project_root / "results/dense4" / f"{domain}_{tag}_{split}.trec"
                bm25 = load_run(bm25_path)
                dense = load_run(dense_path)
                if set(bm25) != set(dense):
                    missing_in_dense = sorted(set(bm25) - set(dense))
                    missing_in_bm25 = sorted(set(dense) - set(bm25))
                    raise ValueError(
                        f"Topic mismatch for {domain} {tag} {split}: "
                        f"missing in dense={missing_in_dense}, "
                        f"missing in BM25={missing_in_bm25}"
                    )

                output_path = output_directory / f"{domain}_{tag}_{split}.trec"
                line_count = 0
                with output_path.open("w", encoding="utf-8") as output:
                    for topic_id in bm25:
                        documents = format_scores(
                            fuse_topic(bm25[topic_id], dense[topic_id], args.k)
                        )
                        for rank, (doc_id, score) in enumerate(documents, start=1):
                            output.write(
                                f"{topic_id} Q0 {doc_id} {rank} {score} {RUN_NAME}\n"
                            )
                            line_count += 1
                print(
                    f"{output_path}: topics={len(bm25)}, lines={line_count} "
                    f"(expected {len(bm25) * LIMIT})"
                )


if __name__ == "__main__":
    main()
