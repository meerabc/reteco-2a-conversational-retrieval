# Project context
I am a beginner student doing a research project for the SemEval-2027 Task 1 (RETECO) shared task.
Sub-track: 2a, conversational retrieval. Given a conversation (history + current turn) and a
document collection, we rank documents so the truly relevant ones come first.
Official metric: nDCG@10 (computed with pytrec_eval). Baseline: BM25.
Domains to use: drones, law, politics, medical sciences (Track 2 / RECOR only).
Data: Hugging Face dataset DataScience-UIBK/RETECO-SemEval2027.
Starter kit: https://github.com/DataScienceUIBK/RETECO

# How you must work with me
- I am a beginner, but I do NOT want a running commentary on each command.
- Do ONE task at a time. Do not build extra things I did not ask for.
- At the end of each task, give a short report with three headings: What I did, Files and folders created, Key results (numbers).
- If something fails or looks wrong, stop and report it. Do not silently work around it.
- Never download files over 100 MB without asking first.
- Never use document IDs as a feature. Rank documents by content only.
- Keep code simple with short comments.
- Develop on train; dev only for final measurement. Record all settings (models, parameters, seeds).
- In every final report, include the raw terminal output of each script you ran, in a code block (first 60 lines if long). Never summarize output instead of showing it.