# Candidate 38: blocked before upload

At 2026-11-13 20:45:24 UTC (2026-11-14 05:45:24 Asia/Seoul), the single Chrome accessibility recheck returned `Computer Use server error -10005: cgWindowNotFound`. Candidate 38 was **not uploaded or submitted**; no current Public score, rank, leader score, or quota was observed.

The released alias `/tmp/ssu38_cbc9ce2a.csv` exists and its SHA-256 is `cbc9ce2ac6e21309edfdd9aa8d00c73ba1018614a3dd5932e6c3e9f11df63b15`, matching the handoff and [audit 014](/Users/myunhh/orca/workspaces/DataScience/.omo/evidence/leaderboard_push_20261114/audit014-submission38.md). The audit reports artifact-chain and submission-correctness checks passed, with a warning on performance scope; it does not certify a Public improvement.

The last successfully observed leaderboard and quota, at approximately 17:45 UTC, were leader 0.07811, `m_yunhh` second at 0.07589, and two submissions remaining. Those observations are historical and may have changed. No alternate access method or retry was used in this check.

## Inventory recheck

At 2026-11-13 21:17:03 UTC, `cua.getState()` listed Google Chrome and Finder as running and listed Chrome's existing competition leaderboard tab (`1861019757`), but supplied no native window details for the listed apps. A distinct native Finder probe returned `Computer Use server error -10005: cgWindowNotFound`. The inventory does not identify whether the screen is locked or Chrome is minimized or offscreen. The available documented CUA surface did not expose a restore action without an accessible window; the earlier Orca restore had already failed. No upload or submission was attempted.
