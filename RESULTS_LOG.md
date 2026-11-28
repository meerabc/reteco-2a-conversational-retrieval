# Results log

Running record of experiments, results and interpretations for a conversational retrieval system (SemEval-2027 Task 1, RETECO, sub-track 2a).

Status labels used for interpretations:
- **TESTED**: supported by a bootstrap confidence interval.
- **CONSISTENT WITH**: fits the data but is not proven.
- **HYPOTHESIS**: untested.

## 0. Scope and rules
- Task: given a conversation (current turn plus history) and a document collection, rank documents so that relevant ones come first. Metric: nDCG@10 with binary relevance.
- Data: four Track 2 domains (drones, law, politics, medicalsciences), 76,417 documents, 566 train and 202 dev turns (768 turns in 174 conversations).
- All numbers come from the official train and dev data, scored against the official qrels. The official evaluation phase (January 2027) has not taken place, so no leaderboard result exists or is claimed.
- Rules followed: documents are ranked by content only, never by document ID. The fields `answer`, `gold_doc_ids` and `subquestion_reasoning*` are never used as input.
- The four-domain numbers are not comparable with the published 11-domain averages, because the other seven domains are easier.
- Turns of one conversation share most of their gold documents, so turns are not independent. Confidence intervals therefore resample conversations, not turns.

## 1. Official BM25 baseline
- The official baseline was run on Colab. All 16 per-domain values and the 4 macro averages equal the published values.
- A separate scorer (`score.py`) with `check_baseline.py` reproduces every official number exactly.
- Macro nDCG@10 over the four domains: turn only, train .1311 and dev .1381. With history, train .3143 and dev .2835.
- Evidence: `notebooks/01_official_bm25_baseline.ipynb`, `screenshots/01_baseline_results.png`, `results/scorer_check_output.txt`, `results/baseline/summary.json`.
- Observation: on the pooled train and dev turns, recall@100 of BM25 with history is .788 (macro) while its nDCG@10 is .307. Many relevant documents are retrieved but ranked too low (see section 6).
- HYPOTHESIS: a reranker can recover part of the gap between nDCG@10 and the oracle ceiling measured in section 6. The headroom is measured; whether a real reranker captures it is not yet tested.

## 2. Dense retrieval (Qwen3-Embedding-0.6B)
Setup: sentence-transformers, fp16 on a T4 GPU. Query prompt: "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:". Documents get no prompt. Maximum sequence length 1024 for documents and 2048 for queries. Cosine similarity, top 100 per query. Queries are built exactly as in the official baseline. A first run on drones only (notebook 02) preceded the four-domain run (notebook 04). All 16 run files have topics x 100 lines, and the drones numbers of the two runs are identical.

Evidence: `notebooks/02_dense_drones.ipynb`, `notebooks/03_embed_remaining_domains.ipynb`, `notebooks/04_dense_all_domains.ipynb`, the matching screenshots, `results/bootstrap_dense_vs_bm25.txt`.

Macro nDCG@10 over the four domains:

| | Train BM25 / dense | Dev BM25 / dense | Pooled BM25 / dense |
|---|---|---|---|
| Turn only | .1311 / .2931 | .1381 / .2351 | .1331 / .2777 |
| +History | .3143 / .4230 | .2835 / .3456 | .3072 / .4026 |

Per-domain pooled results, BM25 to dense (95% CI of the difference), turn only:
- drones .148 to .221 (+.074 [+.014, +.134])
- law .108 to .243 (+.135 [+.082, +.192])
- politics .159 to .318 (+.159 [+.110, +.210])
- medicalsciences .118 to .329 (+.210 [+.160, +.264])

Per-domain pooled results, with history:
- drones .311 to .332 (+.021 [-.040, +.082], contains 0)
- law .293 to .377 (+.084 [+.009, +.158])
- politics .412 to .513 (+.101 [+.051, +.152])
- medicalsciences .214 to .389 (+.175 [+.118, +.238])

Macro difference (dense minus BM25): turn only +.145 [+.117, +.173]; with history +.095 [+.065, +.127].

Findings:
- TESTED: dense beats BM25 without history in all four domains and on the macro average (all intervals exclude 0).
- TESTED: dense beats BM25 with history on the macro average and in law, politics and medicalsciences. In drones the two are indistinguishable.
- TESTED: the three dev-only cells where BM25 scores higher (drones in both settings, law with history) all have intervals containing 0, so they are consistent with noise. Dev has only 11 to 15 conversations per domain.
- The dev-only macro difference with history is +.062 [-.001, +.121]. It is borderline because of the small sample. The pooled result (174 conversations) is more informative.
- CONSISTENT WITH: dense wins on short queries because a bare follow-up question shares few words with the gold documents, so BM25 has little to match, while dense matches meaning.
- History helps BM25 more than dense (macro, train: BM25 .131 to .314, dense .293 to .423). CONSISTENT WITH: pasted history supplies the topic words BM25 lacked, while a single vector of a long pasted history dilutes the current question for dense. Not tested directly.
- HYPOTHESIS: rewriting the conversation into a standalone query helps dense retrieval more than BM25.
- Medicalsciences gains least from history under dense (pooled .329 to .389, versus politics .318 to .513). The cause is unknown. HYPOTHESIS only.

## 3. Cluster bootstrap method
- Whole conversations are resampled with replacement within each domain: 10,000 resamples, seed 0. The macro value is the mean of the four domain means.
- Comparisons are paired: all systems are scored on the same resampled conversations. The 95% interval runs from the 2.5th to the 97.5th percentile.
- Pooling train and dev is valid because no component was trained or tuned. Dev-only results are shown as a second view. Dev is a subset of the pooled data, so the two views are not independent evidence.
- The intervals describe new conversations from these four domains, not other domains.
- Evidence: `analyze_bootstrap.py`, `compare_systems.py`, `results/bootstrap_dense_vs_bm25.txt`.

## 4. Hybrid fusion (reciprocal rank fusion, equal weights)
RRF score = 1/(k + rank in BM25) + 1/(k + rank in dense), using the top 100 of each list. k = 60 was fixed in advance as the main setting. Ties are broken by dense rank, never by document ID. Evidence: `fuse_rrf.py`, `compare_systems.py`, `results/compare_hybrid_k*.txt`.

Hybrid minus dense, pooled macro (95% CI):

| k | Turn only | +History |
|---|---|---|
| 10 | -.0373 [-.052, -.022] | -.0142 [-.033, +.004] |
| 30 | -.0491 [-.069, -.030] | -.0212 [-.042, -.001] |
| 60 (main) | -.0525 [-.073, -.032] | -.0249 [-.046, -.004] |
| 100 | -.0535 [-.075, -.033] | -.0267 [-.048, -.006] |

Hybrid minus BM25 is positive for every k (turn only +.091 to +.107; with history +.069 to +.081), and all intervals exclude 0.

Findings:
- TESTED: equal-weight RRF improves on BM25 but does not beat dense for any k in {10, 30, 60, 100}. At k = 10 with history the difference is statistically indistinguishable from zero.
- TESTED: smaller k gives a smaller loss, in a monotone order. k = 10 was the best of four values and was identified after seeing the results, so it does not replace k = 60 as the main setting.
- Across the 8 pooled domain and query-type cells, hybrid minus dense falls as BM25 falls further behind dense (from +.033 for drones with history to -.112 for medicalsciences turn only). CONSISTENT WITH: equal weights give a weak retriever the same influence as a strong one.
- HYPOTHESIS: weighted fusion could do better. Not tested, to avoid tuning on the evaluation data.
- Dev-only results change sign between cells (for example drones turn only: dev +.075, pooled -.019), which illustrates the noise of small dev sets.
- Decision: fusion work stops here. The remaining headroom is in query rewriting and reranking.

## 5. LLM query rewriting (Qwen3-4B-Instruct-2507, prompt v1)
Setup: Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0), fp16, greedy decoding, at most 100 new tokens. The model sees only the current question and the conversation history, and writes one standalone search query. Turn 1 of each conversation has no history and keeps its original query. 444 train turns were rewritten (median 19 words, maximum 40; none empty). Prompt v1 is stored verbatim in `results/rewrites/qwen3-4b-v1_train.json`. Only the train split was used; dev was not scored. Evidence: `notebooks/05_query_rewriting.ipynb`, `screenshots/05a_rewrite_vs_baselines.png`, `screenshots/05b_rewrite_plus_history.png`.

Audit of added names: 14 of 444 rewrites (3.2%) contain a capitalized word that appears in neither the question nor the history. Most are harmless expansions (for example "US" to "United States"). About 2 look like real inventions ("Bostick v. United States", "Amin Jumblatt"), and a few additions are plausible but unverified. The audit catches only capitalized words.

Dense retrieval on train, macro nDCG@10 over four domains:

| Query | nDCG@10 |
|---|---|
| Turn only | .2931 |
| Rewrite v1 | .3301 |
| +History (pasted) | .4230 |
| Rewrite v1 + history | .4258 |

Paired differences, 95% cluster-bootstrap CI (macro):
- Rewrite v1 minus +history: -.0928 [-.1224, -.0648]. Excludes 0 in drones, law and politics; medicalsciences is borderline (-.037 [-.079, +.002]).
- Rewrite v1 minus turn only: +.0371 [+.0167, +.0582]. Excludes 0 in law and politics only.
- Rewrite v1 + history minus +history: +.0028 [-.0033, +.0090]. All four domain intervals contain 0.

Findings:
- TESTED: for dense retrieval, a v1 rewrite alone is worse than the pasted history, and it is better than the bare question.
- TESTED: adding the v1 rewrite to the pasted history gives no detectable gain.
- The earlier hypothesis that rewriting helps dense retrieval more than a pasted history is refuted for prompt v1.
- CONSISTENT WITH: the pasted history contains earlier answers written from the same gold documents, so it carries content words that match them, while a short rewrite drops that information. Not tested directly.
- Added names are not the cause of the loss (below 1% clear inventions); the loss comes from information being dropped.
- Not tested: rewriting for BM25; other prompts or larger models. Decision: no further prompt versions for now, because reranking addresses a larger gap.

## 6. Reranking headroom (candidate lists)
Measured with `headroom.py` on the pooled train and dev turns, macro over the four domains. recall@100 is the share of gold documents inside the top 100. The oracle nDCG@10 is the score a perfect reordering of the same 100 documents would reach; it is an upper bound, not an estimate of what a reranker achieves. Evidence: `headroom.py`, `results/headroom.txt`.

| Candidate list | recall@100 | nDCG@10 | oracle nDCG@10 |
|---|---|---|---|
| BM25 turn only | .5356 | .1331 | .5670 |
| Dense turn only | .7567 | .2777 | .7779 |
| Hybrid k=60 turn only | .7476 | .2252 | .7707 |
| BM25 +history | .7880 | .3072 | .8147 |
| Dense +history | .9335 | .4026 | .9429 |
| Hybrid k=60 +history | .9266 | .3777 | .9376 |

Findings:
- Measured: for dense with history, almost all gold documents are inside the top 100 (recall .9335), but nDCG@10 is only .4026, so the main gap is ordering, not finding documents.
- Measured: pasted history raises dense recall@100 from .7567 to .9335.
- Hybrid has slightly lower recall and oracle than dense alone, so dense with history is used as the candidate list for reranking.

Depth: reranking only the top K=50 of dense with history keeps recall .8606 and oracle .8801 (macro, pooled), against .9335 and .9429 at K=100. K=50 was chosen before running any reranker to halve the cost. Evidence: results/headroom_k50.txt, results/headroom_k30.txt.

## 7. Reranking with Qwen3-Reranker-0.6B
Setup: Qwen/Qwen3-Reranker-0.6B (Apache-2.0), fp16 on a T4. The model gets the model-card instruction ("Given a web search query, retrieve relevant passages that answer the query"), the query (current question plus "Conversation History:" plus history, as in the +history baseline) and one document cut to its first 512 tokens. The score is the "yes" logit minus the "no" logit. Candidates are the top 50 of dense retrieval with history; reranked documents are written in strictly decreasing score order, with ties broken by the dense order, never by document ID. No training and no prompt tuning: the instruction is the model-card default, and K = 50 was chosen from recall and oracle values (section 6) before any reranker score existed. A 10-turn timing test on drones used probability scoring; the logit difference replaced it because probabilities saturate. Evidence: `notebooks/06_reranking.ipynb`, `screenshots/06a_rerank_train_scores.png`, `screenshots/06c_rerank_dev_pooled.png`, `results/rerank_k50/scores_*.json`.

Macro nDCG@10 over four domains, reranked minus dense with history (95% cluster-bootstrap CI):

| Split | Dense +history | Reranked | Difference |
|---|---|---|---|
| Train | .4230 | .5015 | +.0785 [+.042, +.115] |
| Dev | .3456 | .4240 | +.0783 [+.030, +.126] |
| Pooled | .4026 | .4812 | +.0786 [+.049, +.108] |

Pooled per-domain differences: drones +.0875 [+.028, +.144]; law +.0782 [+.020, +.136]; politics +.0069 [-.052, +.063]; medicalsciences +.1417 [+.080, +.203].

Findings:
- TESTED: reranking the top 50 of dense with history improves macro nDCG@10 by about .079 on train, dev and pooled data, and all three intervals exclude 0.
- TESTED: the gain is not distinguishable from zero in politics on any view. Drones, law and medicalsciences are positive on pooled data. On dev alone only medicalsciences excludes 0 (11 to 15 conversations per domain).
- TESTED: ties among reranker scores do not matter. About one duplicate score pair per topic; reversing the tie order changes the train macro by -.0010.
- MEASURED: at K = 50 the oracle is .8801, so the reranker closes roughly a sixth of the gap between the dense score and the ceiling.
- CONSISTENT WITH: medicalsciences gains most because a cross-encoder reads the long history better than a single vector; politics gains least because dense was already strongest there. Neither is tested.
- Cost: about 12 pairs per second on a T4 (train 28,300 pairs in 2,305 s), roughly 4 seconds per query for 50 candidates.
- Limits: 0.6B reranker on train, dev and pooled data (a 4B comparison on dev only, section 7b), one instruction text, K = 50 only. Documents beyond rank 50 are never reranked.

## 7b. Larger reranker on dev (Qwen3-Reranker-4B)
Same procedure as section 7 (same instruction text, K = 50, dense +history candidates, yes-minus-no logit, ties in dense order), run on the dev split only, because a train run was estimated at about 3 hours on a free GPU (Kaggle, one of two T4s, batch size 8, fp16, 8.0 GB after loading). 0.6B remained the main system: it was chosen before any 4B score existed. Evidence: `notebooks/07-rerank-4b-kaggle.ipynb`, `screenshots/07a_rerank4b_dev_results.png`, `results/rerank4b_k50/scores_*_dev.json`.

Dev nDCG@10 (11 to 15 conversations per domain):

| Domain | Dense +history | 0.6B | 4B |
|---|---|---|---|
| drones | .2552 | .3348 | .2894 |
| law | .3249 | .4122 | .4523 |
| politics | .4563 | .4742 | .5412 |
| medicalsciences | .3462 | .4748 | .4515 |
| Macro | .3456 | .4240 | .4336 |

Paired differences, 95% cluster-bootstrap CI (macro): 4B minus dense +.0880 [+.033, +.139]; 4B minus 0.6B +.0096 [-.035, +.054]; 0.6B minus dense +.0783 [+.030, +.126]. Per-domain 4B minus 0.6B: drones -.045, law +.040, politics +.067, medicalsciences -.023, all intervals containing 0.

Findings:
- TESTED: 4B improves on dense with history on dev (interval excludes 0), as 0.6B does.
- TESTED: 4B and 0.6B are not distinguishable on dev (macro difference +.0096, interval contains 0). Per-domain differences change sign and are within noise.
- MEASURED: 4B took 3,414 s for 10,100 pairs (about 3.0 pairs per second), roughly 4.5 times slower than 0.6B (761 s on a Colab T4 with batch size 32). The platforms and batch sizes differed, so the ratio is approximate.
- Not tested: whether 4B helps in politics on train and pooled data; 4B on train was not run because of the compute cost.

## 8. Final pooled ablation
All systems scored together on the same resampled conversations (pooled train and dev, 10,000 resamples, seed 0). Evidence: `make_ablation.py`, `results/ablation_pooled.txt`, `screenshots/08_ablation_pooled.png`.
- Macro nDCG@10 with history: BM25 .3072, dense .4026, hybrid k=60 .3777, dense plus rerank 0.6B .4812. Turn only: BM25 .1331, dense .2777, hybrid .2252.
- TESTED: reranked minus dense +.0786 [+.0486, +.1084]; reranked minus BM25 +.1740 [+.1346, +.2108], excluding 0 in all four domains. In politics, reranked minus dense contains 0 [-.0520, +.0628].
- Intervals in this file differ from earlier files in the third decimal because the random stream is consumed in a different order; no conclusion changes. Drones BM25 with history is .3107 here and .3106 in the early drones screenshot (rounding in the fourth decimal).

## 9. Not done (future work)
- Rewriting for BM25 (rewrites exist); weighted fusion tuned on train only.
- Per-domain and turn-depth analysis and failure analysis of the reranked system.
- Registration for the January 2027 evaluation phase.
- Working rule: every number in a report must be copied from a committed result file.