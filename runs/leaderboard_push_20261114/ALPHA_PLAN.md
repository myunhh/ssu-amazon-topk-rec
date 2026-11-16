# AlphaRec-derived retriever

Primary paper: https://proceedings.iclr.cc/paper_files/paper/2025/file/e4bab1843c8d5a69f5abfd0824593493-Paper-Conference.pdf
Official implementation snapshot:
https://github.com/LehengTHU/AlphaRec/blob/4b6c6cf378f292c31dd75b09a8075e8344561415/models/General/AlphaRec.py

Use the provided-data frozen BGE-rich item embeddings, observed-item averages for
user features, a shared1024→512→64 MLP, two symmetrically normalized bipartite
graph propagation layers, average of all layers, and cosine InfoNCE temperature0.15.
There are no learned item/user ID tables. Only the current world's observed
interactions enter averages, graph construction, positive pairs and known-item
negative exclusion. Shared uniform negative pools are an explicitly documented
sampling adaptation from the official independent-negative implementation.

Projector/loss execute on MPS; sparse propagation executes on CPU with autograd
through the device transfers. First validate an actual short MPS run after the
CG candidate queue releases MPS. Continue to600 steps with checkpoint/evaluation
every50 steps. Select s0 checkpoints explicitly on the reused holdout; use fixed
selected step counts for inner/deployment worlds. Measure real heldout Top20,
new Top100 positives and contribution to the existing reranker/blend.

This is a local adaptation of a published method, not a claimed faithful numeric
reproduction or a guaranteed improvement. No external interaction data are used.
