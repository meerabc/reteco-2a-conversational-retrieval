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
- Observation: recall@100 of BM25 with history is about .76, while its nDCG@10 is about .28. Many relevant documents are retrieved but ranked too low.
- HYPOTHESIS: reranking the top 100 has large headroom. Not yet tested.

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

## 5. Open research items
- LLM query rewriting into standalone queries, evaluated with BM25 and dense.
- Reranking of the top 100 candidates.
- Ablation table (BM25, dense, hybrid, rewriting, reranking) with per-domain and turn-depth analysis and failure analysis.
- Registration for the January 2027 evaluation phase.
- Rule for the final report: every number must be copied from a committed result file.