# Sparse item relation model

Primary reference: Ning and Karypis, SLIM (ICDM2011),
https://experts.umn.edu/en/publications/slim-sparse-linear-methods-for-top-n-recommender-systems/

This is a neighbor-restricted approximation, not a claim to reproduce the paper's
full solver or achieve SoTA. Fit positive ElasticNet coefficients for each target
item using up to400 cosine co-occurrence neighbors, with the target itself excluded.
Use the observed partition only; evaluate unseen items with the same123263 denominator.

Three prespecified (L1,L2) settings: (0.1,100), (0.1,500), (1,100).
Measure standalone accuracy and genuine additional held-out items beyond the
existing candidate pool. If the signal is complementary, add its score/rank to a
matched reranker experiment. Do not submit on candidate coverage alone.

Local environment is unchanged. Four CPU threads fit item regressions; BLAS and
OpenMP use one thread to avoid oversubscription. No GPU/dependency changes.
