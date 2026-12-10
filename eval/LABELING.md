# Building a trustworthy retrieval benchmark

The current `queries.json` (10 queries, mostly paraphrases of a paper's own title) is a
smoke test, not evidence of retrieval quality. To get a benchmark you can trust:

1. **Write queries independently of the titles.** Have someone who has not seen the
   retriever's output write 50-100 realistic information needs (topic, method or
   question style). Do not copy a paper's title.
2. **Pool candidates.** For each query, take the union of the top 20 results from every
   configuration in `eval/evaluate.py` (TF-IDF, BM25, reranker, fusions). Judging only
   one system's results biases the labels toward that system.
3. **Label with at least two people** on a graded scale (0 = irrelevant, 1 = related,
   2 = directly relevant) and measure agreement (Cohen's kappa). Resolve conflicts.
4. **Store labels as exact file names** in `relevant_files` (a file listed there must
   exist; `eval/validate_labels.py` and the test-suite enforce this).
5. **Freeze** the benchmark and the corpus version; report the git commit, corpus size
   and 95% intervals with every result (`python -m eval.evaluate --out ...` does this).
6. A configuration is only "better" if its interval clearly separates from the
   baseline on enough queries; with ~10 queries it will not.
