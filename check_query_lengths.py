import json

# Build the same "+history" query text as the official baseline, then count words per query.
for dom in ["drones", "law", "medicalsciences", "politics"]:
    lengths = []
    for split in ["train", "dev"]:
        path = f"reteco_data/track2_recor/{dom}/benchmark_{split}.json"
        convs = json.load(open(path, encoding="utf-8"))
        for c in convs:
            for t in c["turns"]:
                q = t["query"]
                hist = t.get("conversation_history", "")
                if hist and hist != "No previous conversation.":
                    q = q + "\n\n" + "Conversation History:\n" + hist
                lengths.append(len(q.split()))
    lengths.sort()
    n = len(lengths)
    over = sum(1 for x in lengths if x > 380) / n
    print(f"{dom:16s} turns={n}  median={lengths[n//2]}  p90={lengths[int(n*0.9)]}  max={lengths[-1]}  share over 380 words={over:.2f}")