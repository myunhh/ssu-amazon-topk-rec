# Candidate expansion experiments

Continue from the observed best Public submission32 (0.07580). Submission35 was
0.07575, so it is not the baseline to beat. Use the established local venv and
MPS/CPU environment; no new dependencies or paid compute.

1. Measure top20/50/100 retrieval and incremental true-item coverage of Content-Gram
   EASE, CLIP item-neighbor CF, and large-rich-text item-neighbor CF on s0. All
   histories and review aggregates must exclude the evaluated holdout.
2. The current candidate frame excludes CG's own top100. An older CG-candidate
   experiment exists, so this is not a novel architecture. Evaluate its expanded
   candidates with the current saved d5L reranker and count correction, with an
   exact unchanged-candidate control. Fit/validate new rankers only if warranted.
3. If a candidate extension improves ranking, confirm the frozen recipe on a
   second world or independent user-fold diagnostic. State which uncertainty the
   check does and does not cover. Candidate coverage alone is not submission merit.
4. Deploy a supported candidate, validate every CSV row, use the existing Terra
   thread for one Chrome submission and actual score check. Do not spend a Public
   entry on a locally inferior variant merely because it is new. Preserve32.

Retain the existing metadata features as requested, but continue to label their
local aggregate leakage. s0 is a reused development split, not a pristine test.
No new features may use held-out reviews, interaction statistics, or labels.
Save model/data/source hashes and genuine outputs; a pending run is not a result.

Owned paths: src/candidate_expansion.py, tests/test_candidate_expansion.py,
runs/candidate_v1/, and newly numbered submissions. Existing models/source stay intact.
