# Round 2: core-aware prior experiment

**Recommendation: retain submission 30's current postprocessing. The new prior did not pass the held-out-user gate, so no test scores or submission were exported.**

## Model and fit check

Implemented `src/core_prior.py`; reproducible experiment: `runs/core_prior/evaluate.py`. Let original count `N ~ pi`, `N >= core`, and each thinning retain `p=0.8`. At depth `d`, `C_d | N ~ Binomial(N,p^d)`. The immediately preceding holdout has conditional mean

`m_d(c) = p^(d-1)(1-p)/(1-p^d) * (E[N | C_d=c] - c)`.

Thus real test uses `d=1`, s0 validation uses `d=2`, and inner validation uses `d=3`. Using `E[N-c]` directly in s0 would incorrectly include the original hidden test interactions. EM uses 300 iterations over counts `core..5999`, with a negligible probability floor for unsupported tails.

For the requested full-train diagnostic, I fitted each prior on one item-ID parity and predicted the other, then reversed. This prevents an item's full count from informing its own prediction. The following errors are item-frequency-weighted absolute differences between predicted and actual **bucket means**, not individual-item MAE; inner results pool three splits.

| Core | Held-item count NLL | s0 bucket MAE | Inner bucket MAE |
|---|---:|---:|---:|
| 13 | 3.99196 | 0.05406 | 0.05227 |
| 14 | 3.99196 | 0.05408 | 0.05224 |
| 15 | 3.99194 | 0.05374 | 0.05236 |
| 16 | 3.99241 | 0.05334 | 0.05731 |
| 17 | 3.99896 | 0.10146 | 0.08071 |

Core 15 is compatible with the data; these results do not sharply distinguish 13-16. Core 17 fits worse. Core 15 predicts 123,109 s0 holdouts versus 123,771 actual (-0.53%); inner totals are 295,614 versus 293,127 (+0.85%). Per-user rounding/dependent thinning remains an approximation.

| Observed count | s0 actual / predicted | Inner actual / predicted |
|---|---:|---:|
| 5-7 | 4.157 / 4.224 | 2.721 / 2.785 |
| 8-9 | 3.643 / 3.549 | 2.509 / 2.518 |
| 12-14 | 3.095 / 3.059 | 2.943 / 2.957 |
| 20-29 | 5.646 / 5.659 | 5.665 / 5.644 |

Full diagnostic tables are in `runs/core_prior/fit.json`. For **ranking**, I instead fitted the fixed core-15 prior solely on `tr0` counts at retention 0.64: full-train counts contain va0 labels and cannot enter a strictly clean postprocessor.

## Ranking results

Used both cached J3 raw arrays, fixed candidates, and 18 predeclared arms. Selected the best of 14 new arms on even-ID users; wrote `selection.json` before summarizing odd-ID performance. Odd results were revealed only for that winner and four reference arms.

The primary baseline is count-fixed raw, calibration toward `0.25*c` with gamma 0.15, then the adapted legacy edge: `clip(m_2(c)/(1.25*e_inner(0.8*c)),1,3)^1.5` for `c<15`, otherwise 1. Here `e_inner` interpolates pooled inner-split mean hidden counts. The unrescaled reference uses `e_inner(c)` without 1.25. This preserves submission 30's normalization, cutoff, clipping, and exponent while correcting its world depth.

New **posterior** calibration uses `raw*(scaled m_2(c)/sum_candidate_raw_i)^gamma`; **ratio** uses `raw*(m_2(c)/m_3(f*c))^gamma`, with `f=0.8` for count-fixed inputs and 1 otherwise.

| Postprocessor | Even, count-fixed | Even, unrescaled | Odd, count-fixed |
|---|---:|---:|---:|
| Calibration 0.15 only | .069923 | .069712 | .071397 |
| Adapted legacy baseline | .069891 | .069777 | .071494 |
| Posterior gamma .05, selected | **.070135** | .069549 | **.071122** |
| Posterior gamma .15 | .069809 | .069728 | sealed |
| Posterior gamma .30 | .068378 | .068980 | sealed |
| Posterior gamma .50 | .062768 | .064313 | sealed |
| Ratio gamma .25 | .070102 | .069094 | sealed |
| Ratio gamma .75 | .070053 | .069175 | sealed |
| Ratio gamma 1.50 | .070070 | .069159 | sealed |

The selected arm gained **15 even-user hits** but lost **23 odd-user hits**: held-out delta **-0.000372**, paired 95% CI **[-0.000988, +0.000244]**. Its all-user recall is .070629 versus baseline .070694. The baseline edge itself adds only four hits over calibration alone, not convincing evidence for a new edge setting. Aggregate count prediction is good; strong marginal correction damages personalized ranking.

Intervals use `boost_cv.compare` and `sim_deploy.outer_eval()['den']`, with the finite-sample adjustment for the 18,021-user held-out half, independently checked against the direct paired-residual formula. Both calibration-only references reproduce stored per-user hits exactly. Results: `runs/core_prior/result.json`; checks: `verification.json`. Execution took 27 seconds, peak RSS 576 MB, with OpenMP/BLAS capped at two threads; no GPU calls. Lint, diagnostics, analytical thinning checks, CLI help, and invalid-input checks passed.

## Critique of A-E

- **A:** Match augmentation count between simulation and deployment before adopting s0..s3: J2/J3 saturation does not validate four-view training. Capacity selection still needs a fresh outer split after the current sweep.
- **B:** Proceed, but test incremental deployment gain; coarsening can remove legitimate metadata signal as well as fingerprints.
- **C:** Do not deploy this round's prior or reinterpret the even-user win as evidence.
- **D:** Standalone recall superiority is the wrong acceptance gate. A weaker complementary expert can improve the final reranker; compare equal-budget mean versus multi-interest readouts, then incremental clean pipeline recall and candidate coverage. Shared selected s0 features do not guarantee selection bias cancels across arms with different reliance on attention.
- **E:** Freeze blend weights before held-out evaluation. Compare probability blending with the existing global rank-to-probability remapping under identical postprocessing; reserve the user's LB probe for a clean-confirmed improvement.
