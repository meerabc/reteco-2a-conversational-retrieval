# Conversational retrieval for SemEval-2027 Task 1 (RETECO), sub-track 2a

An individual student project by Meerab Chaudhary (NUST SEECS, Pakistan). It builds and evaluates a retrieval pipeline (BM25, dense retrieval, hybrid fusion, LLM query rewriting, LLM reranking) on four domains of the RETECO conversational retrieval task.

> **Status and honesty note.** The official evaluation phase (January 2027) has not taken place, so there is **no leaderboard result** and none is claimed. Every number below comes from the official train and dev data of four domains, scored against the official qrels with my own scorer (`score.py`), which reproduces all official BM25 baseline numbers exactly. The full experiment record, with a status label on each interpretation (TESTED, CONSISTENT WITH, HYPOTHESIS), is in [`RESULTS_LOG.md`](RESULTS_LOG.md). Every number in this README is copied from a committed result file or from that log.

## Contents

1. [Task and data](#1-task-and-data)
2. [Method notes: the metric and the statistics](#2-method-notes-the-metric-and-the-statistics)
3. [Systems and results, stage by stage](#3-systems-and-results-stage-by-stage)
4. [Final ablation (pooled train and dev)](#4-final-ablation-pooled-train-and-dev)
5. [What the results do and do not show](#5-what-the-results-do-and-do-not-show)
6. [Limitations](#6-limitations)
7. [Rules compliance](#7-rules-compliance)
8. [Compute and settings](#8-compute-and-settings)
9. [Repository layout](#9-repository-layout)
10. [Reproducing the results](#10-reproducing-the-results)
11. [Not done (future work)](#11-not-done-future-work)

## 1. Task and data

Given a conversation (history plus current question) and a document collection, rank the documents so that the relevant ones come first. Official metric: nDCG@10 with binary relevance, computed with pytrec_eval. Official baseline: BM25 (from the [starter kit](https://github.com/DataScienceUIBK/RETECO)).

I use four small Track 2 (RECOR) domains: drones, law, politics and medical sciences, from the Hugging Face dataset `DataScience-UIBK/RETECO-SemEval2027`. Together they have 76,417 documents and 768 turns in 174 conversations (566 train turns, 202 dev turns). The data is not included in this repository.

| Domain | Conversations (train+dev) | Turns (train+dev) | Dev conversations | Dev turns |
|---|---|---|---|---|
| drones | 37 | 142 | 11 | 38 |
| law | 50 | 230 | 15 | 66 |
| politics | 43 | 213 | 13 | 54 |
| medicalsciences | 44 | 183 | 13 | 44 |

Source: [`results/bootstrap_dense_vs_bm25.txt`](results/bootstrap_dense_vs_bm25.txt). The four-domain numbers are **not comparable** with published 11-domain averages, because the other seven domains are easier.

Two query types are used throughout:
- **Turn only**: the current question alone.
- **+History**: the question followed by "Conversation History:" and the history, built exactly as in the official baseline.

## 2. Method notes: the metric and the statistics

**nDCG@10.** For each query the top 10 ranked documents are scored. A relevant document at rank 1 counts fully, and the credit shrinks with rank (logarithmic discount). The score is divided by the best possible score, so it runs from 0 to 1. The reported value is the mean over queries per domain, and the **macro** value is the mean of the four domain means.

**Cluster bootstrap.** Turns of one conversation share most of their gold documents, so turns are not independent. Confidence intervals therefore resample whole *conversations* with replacement, within each domain (10,000 resamples, seed 0). Comparisons are paired: all systems are scored on the same resampled conversations. The 95% interval runs from the 2.5th to the 97.5th percentile. An interval that contains 0 means the difference is not distinguishable from noise.

**Pooling.** Train and dev are pooled for the main comparison because no component was trained or tuned on them. Dev-only results are shown as a second view; dev is a subset of the pooled data, so the two views are not independent evidence. The intervals describe new conversations from these four domains, not other domains.

## 3. Systems and results, stage by stage

### 3.1 Official BM25 baseline

The official baseline was run unchanged on Colab. All 16 per-domain values and the 4 macro averages equal the published values. My separate scorer (`score.py`, checked by `check_baseline.py`; output in [`results/scorer_check_output.txt`](results/scorer_check_output.txt)) reproduces every official number exactly. Macro nDCG@10: turn only train 0.1311, dev 0.1381; with history train 0.3143, dev 0.2835.

![Official BM25 baseline, macro nDCG@10](screenshots/01_baseline_results.png)

### 3.2 Dense retrieval (Qwen3-Embedding-0.6B)

Documents and queries are embedded with Qwen3-Embedding-0.6B (1024-dimensional vectors) and ranked by cosine similarity, top 100 per query. A first run on drones alone preceded the four-domain run; the drones numbers of the two runs are identical.

![Dense vs BM25 on drones](screenshots/02_dense_drones_results.png)

![Embedding the remaining domains](screenshots/03_embedding_remaining_domains.png)

![Dense vs BM25 on all four domains, train and dev](screenshots/04_dense_all_domains_results.png)

Pooled train+dev, macro nDCG@10 (source: [`results/ablation_pooled.txt`](results/ablation_pooled.txt)): turn only BM25 0.1331, dense 0.2777 (+0.1446 [+0.1167, +0.1729]); with history BM25 0.3072, dense 0.4026 (+0.0954 [+0.0646, +0.1261]). In drones with history the two are indistinguishable.

### 3.3 Hybrid fusion (reciprocal rank fusion)

RRF score = 1/(k + rank in BM25) + 1/(k + rank in dense), equal weights, top 100 of each list; ties broken by dense rank, never by document ID. k = 60 was fixed in advance as the main setting. Hybrid minus dense, pooled macro (from the log, section 4; files `results/compare_hybrid_k*.txt`):

| k | Turn only | +History |
|---|---|---|
| 10 | -0.0373 [-0.052, -0.022] | -0.0142 [-0.033, +0.004] |
| 30 | -0.0491 [-0.069, -0.030] | -0.0212 [-0.042, -0.001] |
| 60 (main) | -0.0525 [-0.073, -0.032] | -0.0249 [-0.046, -0.004] |
| 100 | -0.0535 [-0.075, -0.033] | -0.0267 [-0.048, -0.006] |

Equal-weight RRF improves on BM25 but does not beat dense for any k. k = 10 was the best of four values and was identified after seeing the results, so it does not replace k = 60 as the main setting. Weighted fusion was not tested, to avoid tuning on evaluation data.

### 3.4 Headroom: where is the gap?

[`results/headroom.txt`](results/headroom.txt), pooled train+dev, macro. recall@100 is the share of gold documents inside the top 100; the oracle nDCG@10 is the score a perfect reordering of the same 100 documents would reach (an upper bound, not an estimate of what a reranker achieves).

| Candidate list | recall@100 | nDCG@10 | oracle nDCG@10 |
|---|---|---|---|
| BM25 turn only | 0.5356 | 0.1331 | 0.5670 |
| Dense turn only | 0.7567 | 0.2777 | 0.7779 |
| Hybrid k=60 turn only | 0.7476 | 0.2252 | 0.7707 |
| BM25 +history | 0.7880 | 0.3072 | 0.8147 |
| Dense +history | 0.9335 | 0.4026 | 0.9429 |
| Hybrid k=60 +history | 0.9266 | 0.3777 | 0.9376 |

For dense with history almost all gold documents are inside the top 100, but nDCG@10 is only 0.4026: the main gap is ordering, not finding documents. This motivated reranking. Dense with history was used as the candidate list. Reranking only the top K = 50 keeps recall 0.8606 and oracle 0.8801 (`results/headroom_k50.txt`); K = 50 was chosen before any reranker score existed, to halve the cost.

### 3.5 LLM query rewriting (Qwen3-4B-Instruct-2507, prompt v1) — train split only

The model sees only the current question and the history and writes one standalone search query (444 train turns rewritten; median 19 words, maximum 40; turn 1 of each conversation keeps its original query). Prompt v1 is stored verbatim in [`results/rewrites/qwen3-4b-v1_train.json`](results/rewrites/qwen3-4b-v1_train.json). Dense retrieval on train, macro nDCG@10:

| Query | nDCG@10 |
|---|---|
| Turn only | 0.2931 |
| Rewrite v1 | 0.3301 |
| +History (pasted) | 0.4230 |
| Rewrite v1 + history | 0.4258 |

Rewrite minus pasted history: -0.0928 [-0.1224, -0.0648]. Rewrite plus history minus pasted history: +0.0028 [-0.0033, +0.0090], not distinguishable from zero. **This is a negative result**: for prompt v1, a rewrite alone is worse than the pasted history, and adding it gives no detectable gain. An audit of added names found 14 of 444 rewrites (3.2%) with a capitalized word absent from the question and history, about 2 of which look like real inventions; the loss comes mainly from information being dropped. Only one prompt and one model were tried; dev was not scored.

![Rewrite vs baselines](screenshots/05a_rewrite_vs_baselines.png)

![Rewrite plus history](screenshots/05b_rewrite_plus_history.png)

### 3.6 Reranking with Qwen3-Reranker-0.6B

The reranker reads the query (question plus history, as in the +history baseline) and one document cut to its first 512 tokens, and outputs a relevance score (the "yes" logit minus the "no" logit). Candidates are the top 50 of dense retrieval with history; reranked documents are written in strictly decreasing score order, ties broken by the dense order, never by document ID. No training and no prompt tuning: the instruction is the model-card default ("Given a web search query, retrieve relevant passages that answer the query").

Macro nDCG@10, reranked minus dense with history (95% cluster-bootstrap CI):

| Split | Dense +history | Reranked | Difference |
|---|---|---|---|
| Train | 0.4230 | 0.5015 | +0.0785 [+0.042, +0.115] |
| Dev | 0.3456 | 0.4240 | +0.0783 [+0.030, +0.126] |
| Pooled | 0.4026 | 0.4812 | +0.0786 [+0.049, +0.108] |

Ties among reranker scores do not matter: about one duplicate score pair per topic, and reversing the tie order changes the train macro by -0.0010 (0.5015 to 0.5005).

![Reranking, train scores](screenshots/06a_rerank_train_scores.png)

![Reranking, train bootstrap and tie test](screenshots/06b_rerank_train_bootstrap_ties.png)

![Reranking, dev and pooled](screenshots/06c_rerank_dev_pooled.png)

### 3.7 Larger reranker (Qwen3-Reranker-4B) — dev split only

Same procedure as 3.6, dev split only, because a train run was estimated at about 3 hours on a free GPU. The 0.6B model remained the main system; it was chosen before any 4B score existed.

| Domain (dev) | Dense +history | 0.6B | 4B |
|---|---|---|---|
| drones | 0.2552 | 0.3348 | 0.2894 |
| law | 0.3249 | 0.4122 | 0.4523 |
| politics | 0.4563 | 0.4742 | 0.5412 |
| medicalsciences | 0.3462 | 0.4748 | 0.4515 |
| Macro | 0.3456 | 0.4240 | 0.4336 |

4B minus dense +0.0880 [+0.0326, +0.1390]; 4B minus 0.6B +0.0096 [-0.0354, +0.0536], **not distinguishable** (11 to 15 conversations per domain; per-domain differences change sign).

![4B reranker on dev](screenshots/07a_rerank4b_dev_results.png)

## 4. Final ablation (pooled train and dev)

All systems scored together on the same resampled conversations by [`make_ablation.py`](make_ablation.py); output in [`results/ablation_pooled.txt`](results/ablation_pooled.txt). The script ends with a self-check against earlier verified values (all lines print MATCH).

**With history, nDCG@10:**

| Domain | BM25 | Dense | Hybrid k=60 | Dense + rerank (0.6B) |
|---|---|---|---|---|
| drones | 0.3107 | 0.3317 | 0.3644 | 0.4192 |
| law | 0.2926 | 0.3769 | 0.3608 | 0.4551 |
| politics | 0.4118 | 0.5126 | 0.4706 | 0.5195 |
| medicalsciences | 0.2138 | 0.3892 | 0.3150 | 0.5309 |
| **Macro** | **0.3072** | **0.4026** | **0.3777** | **0.4812** |

**Turn only, nDCG@10** (no reranked run exists for this setting):

| Domain | BM25 | Dense | Hybrid k=60 |
|---|---|---|---|
| drones | 0.1479 | 0.2214 | 0.2029 |
| law | 0.1076 | 0.2426 | 0.2109 |
| politics | 0.1585 | 0.3179 | 0.2704 |
| medicalsciences | 0.1183 | 0.3287 | 0.2165 |
| **Macro** | **0.1331** | **0.2777** | **0.2252** |

**Paired differences with history (95% cluster-bootstrap CI):**

| Domain | Dense − BM25 | Hybrid − dense | Reranked − dense | Reranked − BM25 |
|---|---|---|---|---|
| drones | [-0.0397, +0.0804] contains 0 | [-0.0010, +0.0651] contains 0 | [+0.0282, +0.1435] excludes 0 | [+0.0385, +0.1749] excludes 0 |
| law | [+0.0113, +0.1579] excludes 0 | [-0.0609, +0.0315] contains 0 | [+0.0197, +0.1359] excludes 0 | [+0.0751, +0.2433] excludes 0 |
| politics | [+0.0486, +0.1513] excludes 0 | [-0.0776, -0.0086] excludes 0 | [-0.0520, +0.0628] contains 0 | [+0.0369, +0.1773] excludes 0 |
| medicalsciences | [+0.1184, +0.2369] excludes 0 | [-0.1259, -0.0243] excludes 0 | [+0.0802, +0.2025] excludes 0 | [+0.2360, +0.3966] excludes 0 |
| **Macro** | **[+0.0646, +0.1261]** | **[-0.0459, -0.0043]** | **[+0.0486, +0.1084]** | **[+0.1346, +0.2108]** |

**Paired differences, turn only:**

| Domain | Dense − BM25 | Hybrid − dense |
|---|---|---|
| drones | [+0.0138, +0.1343] excludes 0 | [-0.0717, +0.0315] contains 0 |
| law | [+0.0820, +0.1924] excludes 0 | [-0.0693, +0.0046] contains 0 |
| politics | [+0.1098, +0.2104] excludes 0 | [-0.0897, -0.0082] excludes 0 |
| medicalsciences | [+0.1597, +0.2639] excludes 0 | [-0.1449, -0.0793] excludes 0 |
| **Macro** | **[+0.1167, +0.1729]** | **[-0.0734, -0.0319]** |

![Pooled ablation output](screenshots/08_ablation_pooled.png)

## 5. What the results do and do not show

- **Supported by confidence intervals (TESTED):** dense beats BM25 on the macro average with and without history; equal-weight RRF does not beat dense for k in {10, 30, 60, 100}; reranking the top 50 adds about 0.079 macro nDCG@10 (pooled CI [+0.0486, +0.1084]); the reranked system beats BM25 with history in all four domains; v1 rewriting does not help.
- **Not detectable:** a reranking gain in politics (on train, dev and pooled data); a difference between the 0.6B and 4B rerankers on dev.
- **Explanations are hypotheses.** For example, "dense wins on short queries because a bare follow-up shares few words with the gold documents" and "politics gains least because dense was already strongest there" fit the data but were not tested. They are labeled as such in the log.
- **Size of the reranking gain.** At K = 50 the oracle is 0.8801, so the reranker closes roughly a sixth of the gap between the dense score and the ceiling.

## 6. Limitations

- No official leaderboard result; only four of the eleven domains.
- Confidence intervals resample conversations within the four domains, so they do not cover other domains. Dev has only 11 to 15 conversations per domain, so dev-only results are noisy.
- Train and dev are pooled because nothing was trained. The reranking depth K = 50 was chosen from recall and oracle values measured on pooled train and dev, before any reranker score existed, so dev labels informed that design choice.
- The reranking stage uses one instruction text and K = 50 only. The 4B reranker was not run on train.
- Rewriting was evaluated on train only, with one prompt and one model.
- Bootstrap intervals differ slightly in the third decimal between result files, because the random stream is consumed in a different order; no conclusion changes.

## 7. Rules compliance

Documents are ranked by content only, never by document ID. The fields `answer`, `gold_doc_ids` and `subquestion_reasoning*` are never used as input. Retrieval uses only the organizer corpus. Only open-source models were used, all run on free GPUs, and no component was trained.

## 8. Compute and settings

- **Dense:** sentence-transformers, fp16, on a T4 GPU. Query instruction: `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:`; documents get no prompt. Maximum sequence length 1024 (documents) and 2048 (queries). Cosine similarity, top 100 per query. Embedding times (screenshot above): law 20,027 documents in 658 s, medicalsciences 23,297 in 903 s, politics 16,712 in 782 s.
- **Rewriting:** Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0), fp16, greedy decoding, at most 100 new tokens.
- **Reranking:** Qwen/Qwen3-Reranker-0.6B (Apache-2.0), fp16 on a T4; model-card instruction; documents cut to their first 512 tokens. Speed: 28,300 train pairs in 2,305 s (about 12 pairs per second, roughly 4 seconds per query). On dev, 761 s on a Colab T4 with batch size 32.
- **4B reranker:** Kaggle T4 (one of two GPUs), batch size 8, fp16, 8.0 GB after loading: 10,100 dev pairs in 3,414 s (about 3.0 pairs per second). This is roughly 4.5 times slower than the 0.6B model; the platforms and batch sizes differed, so the ratio is approximate.
- **Bootstrap:** 10,000 resamples, seed 0, whole conversations resampled within each domain.
- **Fusion:** RRF with equal weights, k = 60 main setting.

## 9. Repository layout

| Path | Purpose |
|---|---|
| `notebooks/01_official_bm25_baseline.ipynb` | Official BM25 baseline on Colab |
| `notebooks/02_dense_drones.ipynb`, `03_embed_remaining_domains.ipynb`, `04_dense_all_domains.ipynb` | Dense retrieval (drones first, then all four domains) |
| `notebooks/05_query_rewriting.ipynb` | Query rewriting (train) |
| `notebooks/06_reranking.ipynb` | Reranking with the 0.6B model |
| `notebooks/07-rerank-4b-kaggle.ipynb` | 4B reranker on dev (Kaggle) |
| `score.py`, `tests/test_score.py` | My scorer and its tests |
| `check_baseline.py` | Checks the scorer against the official baseline results |
| `analyze_bootstrap.py`, `compare_systems.py`, `fuse_rrf.py`, `headroom.py`, `make_ablation.py` | Analysis scripts |
| `inspect_data.py`, `check_query_lengths.py` | Data inspection helpers |
| `results/` | Result files (text output, scores, committed reranked run files) |
| `screenshots/` | Evidence of notebook and script outputs |
| `RESULTS_LOG.md` | Full experiment log with status labels |

## 10. Reproducing the results

The data, the starter kit, the virtual environment and the large run files are **not** committed (see `.gitignore`). To reproduce:

**Step 1: environment.** The analysis scripts below (scoring, bootstrap, fusion, headroom, ablation) use only the Python standard library; I ran them with Python 3.11.9 on Windows, in a virtual environment that contains nothing but `huggingface_hub` 2.4.0 and its dependencies. The GPU notebooks ran on free T4 GPUs (Colab; Kaggle for notebook 07) in the default environments of those platforms. Notebook 01 installs the starter kit's `requirements.txt`; notebooks 02 to 07 do not pin library versions, and the versions used on Colab and Kaggle were not recorded.

**Step 2: data.** Download the Track 2 files of the four domains from the Hugging Face dataset `DataScience-UIBK/RETECO-SemEval2027` (for example with `huggingface_hub`) so that this layout exists in the project root:

```
reteco_data/track2_recor/<domain>/documents.jsonl
reteco_data/track2_recor/<domain>/benchmark_train.json   benchmark_dev.json
reteco_data/track2_recor/<domain>/qrels_train.txt        qrels_dev.txt
```

where `<domain>` is one of `drones`, `law`, `politics`, `medicalsciences`.

**Step 3: run files.** The scripts read ranked lists in TREC run format from fixed paths. The tag `2a` means turn only and `2a_hist` means with history; `<split>` is `train` or `dev`.

| System | Path | Created by |
|---|---|---|
| BM25 (official) | `results/baseline/baselines_official/track2_recor/<domain>/run_<tag>_<split>.trec` | notebook 01 |
| Dense | `results/dense4/<domain>_<tag>_<split>.trec` | notebooks 02 to 04 |
| Hybrid (RRF) | `results/hybrid_rrf_k<K>/<domain>_<tag>_<split>.trec` | `python fuse_rrf.py --k 60` (the option `--k` sets the RRF constant; default 60) |
| Reranked (0.6B) | `results/rerank_k50/runs/<domain>_2a_hist_<split>.trec` | notebook 06 (committed) |

The GPU notebooks write their outputs on Colab or Kaggle; download them into the paths above. The BM25, dense and hybrid run files are git-ignored, which is why `make_ablation.py` cannot run from a fresh clone before steps 2 and 3 are done.

**Step 4: checks and analyses.** Run from the project root with the virtual environment active.

| Script | Command | What it produces |
|---|---|---|
| `check_baseline.py` | `python check_baseline.py` | my scorer against the official baseline numbers (saved as `results/scorer_check_output.txt`) |
| `analyze_bootstrap.py` | `python analyze_bootstrap.py` | `results/bootstrap_dense_vs_bm25.txt` |
| `headroom.py` | `python headroom.py` (depth 100), `python headroom.py 50`, `python headroom.py 30` | `results/headroom.txt`, `headroom_k50.txt`, `headroom_k30.txt` |
| `compare_systems.py` | `python compare_systems.py 60` | `results/compare_hybrid_k60.txt`; the same for 10, 30 and 100 after running `fuse_rrf.py --k` with that value |
| `make_ablation.py` | `python make_ablation.py` | `results/ablation_pooled.txt` |

Each script prints to the terminal; I saved the output with `| Out-File -Encoding utf8 results\<name>.txt`. The scorer can also be used on any single run: `python score.py --qrels <qrels file> --run <run file> --k 10`.

For example, the final ablation is produced by (UTF-8 output is needed so git treats the file as text):

```
python make_ablation.py | Out-File -Encoding utf8 results\ablation_pooled.txt
Get-Content results\ablation_pooled.txt
```

**What a correct run looks like.** `make_ablation.py` prints two tables and ends with ten self-check lines that must all read `MATCH` (for example `history reranked: 0.4812 expected 0.4812 - MATCH`). Bootstrap intervals are reproducible with seed 0, but tiny differences in the third decimal between files are expected (see Limitations).

## 11. Not done (future work)

- Rewriting for BM25 (rewrites exist for the train split); weighted fusion tuned on train only.
- Per-domain and turn-depth analysis and failure analysis of the reranked system.
- Other rewriting prompts or larger models; the 4B reranker on train.
- Registration for and submission to the official January 2027 evaluation phase.
