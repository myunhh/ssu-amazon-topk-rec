# Large-text reranker pilot

The large rich-text retriever found 1926 true items outside the existing candidate
pool in its Top-100, but this is only a coverage observation. Test its direct
ranking value on fixed candidates with six features: unseen KNN score and rank,
maximum/mean/top-three history cosine similarity, and mean similarity to history
rated at least4. The embeddings are frozen, pre-existing item metadata encodings.
Only each world's observed history determines the user profile and KNN scores.

Use the same45 base features, observed worlds g1/g2/g3, 1500 XGB rounds, depth5,
eta0.02, and deterministic weighted20% negative sampling as the8752-hit seed0
control. Existing small-BGE rich features and large-BGE neural attention trials
are prior related work; this direct large-text reranker block is a new ablation.

First compare seed0. Proceed to seeds0/1/2 only on a positive, consistent signal.
Full-train deployment and a new submission require improvement against the old
8778-hit bagged component, with the final blend treated separately. One reused
s0 with inherited metadata leakage supports qualified screening claims only.
All uploads and Public-score checking use the authorized GPT-6.1 Terra Chrome
computer-use thread. No new upload is justified by coverage alone.
