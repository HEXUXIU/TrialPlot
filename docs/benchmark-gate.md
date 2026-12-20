# Release gate: comparative performance

A small dataset accuracy score is not Agentic AutoML SOTA. Compare to a modern tabular pipeline and to a general ML engineering agent separately.

1. Freeze task IDs, train/test protocol, validation budget, permitted data sources, parser versions and evaluation metrics before tuning.
2. Compare random, entropy and critic with a fixed learner; separately compare complete systems against a fixed strong AutoML baseline and the same OMP base LLM without our additions.
3. For full engineering benchmarks, pin the benchmark revision, task split, agent model, compute, wall time, token budget, retry policy, provider and allowed tools. Use the same evaluator and independently scored submissions. Report qualification, parity, medals and budget over all tasks, including failed/time-out runs. Do not mix MLE-bench Lite and full or infer a cross-paper win from different setups.
4. Account for both acquired training labels and validation labels. Report mean and paired uncertainty, per-domain losses, CPU/GPU time and cost. Keep evaluation scores out of the search.
5. Publish only a precisely scoped reproducible claim if the comparison supports it. Cross-domain or general SOTA is a separate hypothesis. Current result: local pipeline and bounded academic controls only.
