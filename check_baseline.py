import json
from pathlib import Path

from score import evaluate, load_qrels, load_run


PROJECT_ROOT = Path(__file__).resolve().parent
DOMAINS = ["drones", "law", "medicalsciences", "politics"]
SETTINGS = [
    "2a_train",
    "2a_dev",
    "2a_hist_train",
    "2a_hist_dev",
]


def split_for_setting(setting):
    return "dev" if setting.endswith("_dev") else "train"


def main():
    run_root = (
        PROJECT_ROOT
        / "results"
        / "baseline"
        / "baselines_official"
        / "track2_recor"
    )
    data_root = PROJECT_ROOT / "reteco_data" / "track2_recor"
    summary_path = PROJECT_ROOT / "results" / "baseline" / "summary.json"

    with summary_path.open(encoding="utf-8") as file:
        summary = json.load(file)

    official_domains = summary["per_domain"]["track2_recor"]
    official_macro = summary["macro_average"]["track2_recor"]
    our_scores = {}

    print(f"{'domain':<18} {'setting':<16} {'ours':>10} {'official':>10} {'difference':>12}")
    print("-" * 72)
    for domain in DOMAINS:
        our_scores[domain] = {}
        for setting in SETTINGS:
            run_path = run_root / domain / f"run_{setting}.trec"
            qrels_path = data_root / domain / f"qrels_{split_for_setting(setting)}.txt"
            _, mean = evaluate(
                load_run(run_path),
                load_qrels(qrels_path),
                k=10,
            )
            official = official_domains[domain][setting]["NDCG@10"]
            difference = mean - official
            our_scores[domain][setting] = mean
            print(
                f"{domain:<18} {setting:<16} {mean:>10.5f} "
                f"{official:>10.5f} {difference:>12.5f}"
            )

    differences = []
    print("\nMacro-average")
    for setting in SETTINGS:
        ours = sum(our_scores[domain][setting] for domain in DOMAINS) / len(DOMAINS)
        official = official_macro[setting]["NDCG@10"]
        difference = ours - official
        differences.append(abs(difference))
        print(
            f"{setting:<16} {ours:>10.5f} {official:>10.5f} "
            f"{difference:>12.5f}"
        )

    for domain in DOMAINS:
        for setting in SETTINGS:
            differences.append(
                abs(our_scores[domain][setting] - official_domains[domain][setting]["NDCG@10"])
            )

    largest_difference = max(differences, default=0.0)
    if largest_difference < 0.00015:
        print("ALL MATCH")
    else:
        print(f"LARGEST DIFFERENCE: {largest_difference:.5f}")


if __name__ == "__main__":
    main()
