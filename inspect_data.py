import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT / "reteco_data" / "track2_recor"
DOMAINS = ["drones", "law", "politics", "medicalsciences"]


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def document_stats(path):
    document_ids = set()
    lengths = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            document_ids.add(document["doc_id"])
            lengths.append(len(document["content"]))

    average_length = sum(lengths) / len(lengths) if lengths else 0
    return len(document_ids), average_length, document_ids


def benchmark_stats(path, document_ids):
    conversations = load_json(path)
    target_turns = sum(len(conversation["turns"]) for conversation in conversations)
    gold_ids = {
        document_id
        for conversation in conversations
        for turn in conversation["turns"]
        for document_id in turn["gold_doc_ids"]
    }
    missing_ids = sorted(gold_ids - document_ids)
    return len(conversations), target_turns, len(missing_ids), conversations


def qrels_line_count(path):
    with path.open(encoding="utf-8") as file:
        return sum(bool(line.strip()) for line in file)


def print_domain_table(domain):
    domain_root = DATA_ROOT / domain
    document_count, average_length, document_ids = document_stats(
        domain_root / "documents.jsonl"
    )
    train_conversations, train_turns, train_missing, _ = benchmark_stats(
        domain_root / "benchmark_train.json", document_ids
    )
    dev_conversations, dev_turns, dev_missing, _ = benchmark_stats(
        domain_root / "benchmark_dev.json", document_ids
    )
    train_qrels = qrels_line_count(domain_root / "qrels_train.txt")
    dev_qrels = qrels_line_count(domain_root / "qrels_dev.txt")

    print(
        f"{domain:<16} {document_count:>8} {average_length:>14.1f} "
        f"{train_conversations:>10} {train_turns:>7} {dev_conversations:>8} "
        f"{dev_turns:>6} {train_qrels:>11} {dev_qrels:>9} "
        f"{train_missing:>13} {dev_missing:>11}"
    )


def print_drones_example():
    domain_root = DATA_ROOT / "drones"
    document_ids = set()
    documents = {}
    with (domain_root / "documents.jsonl").open(encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            document_ids.add(document["doc_id"])
            documents[document["doc_id"]] = document["content"]

    conversation = load_json(domain_root / "benchmark_train.json")[0]
    print("\nDrones train example")
    print(f"Conversation ID: {conversation['id']}")
    for turn in conversation["turns"]:
        print(f"\nTurn {turn['turn_id']}")
        print(f"Question: {turn['query']}")
        print(f"Conversation history: {turn['conversation_history']}")
        print(f"Gold document IDs: {', '.join(turn['gold_doc_ids'])}")

    first_gold_id = conversation["turns"][0]["gold_doc_ids"][0]
    print(f"\nFirst 500 characters of gold document {first_gold_id}:")
    print(documents[first_gold_id][:500])


print(
    f"{'Domain':<16} {'Docs':>8} {'Avg chars':>14} "
    f"{'Train conv':>10} {'Train turns':>11} {'Dev conv':>8} "
    f"{'Dev turns':>9} {'Train qrels':>11} {'Dev qrels':>9} "
    f"{'Train missing':>13} {'Dev missing':>11}"
)
print("-" * 137)
for domain in DOMAINS:
    print_domain_table(domain)

print_drones_example()
