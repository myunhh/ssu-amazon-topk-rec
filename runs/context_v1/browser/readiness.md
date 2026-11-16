# Kaggle submission readiness

Observed on 2026-11-13 at approximately 04:42 UTC (13:42 Korea time) in the existing Chrome window, using the native Chrome accessibility interface. Competition: https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation/submissions

- The account button displayed `m_yunhh`, and the competition's Submissions page and submission form were accessible.
- The form displayed: "You have 4 submissions remaining today. This resets in 19 hours." The remaining count and reset time may change.
- The form displayed: "Your submission should be a CSV file with 36043 rows and a header." It also listed zip/gz/7z archives as supported.
- The recent submissions list displayed these completed public scores, in recent order:

  | Submission filename | Displayed age | Public score |
  | --- | --- | ---: |
  | `33_rerank_xgbd5N_nometa_it2000_countfix0.8_calib0.15_edgecons1.5.csv` | 18 minutes ago | 0.07506 |
  | `32_rerank_blend3d5L_it1500_countfix0.8_calib0.15_edgecons1.5.csv` | 7 hours ago | 0.07580 |
  | `31_rerank_xgbd5L_it1500_countfix0.8_calib0.15_edgecons1.5.csv` | 7 hours ago | 0.07552 |
  | `30_rerank_blend3_countfix0.8_calib0.15_edgecons1.5.csv` | a day ago | 0.07566 |
  | `29_rerank_aug3split_xgb_countfix0.8_calib0.15_edgecons1.5.csv` | a day ago | 0.07539 |

No file was selected or uploaded and no submission was made. The form was closed, returning Chrome to the submissions list. No screenshot was saved; the observations above come from the native accessibility tree. The Chrome extension tab binding failed with `Cannot read properties of undefined (reading 'timeoutMs')`; the native Chrome interface worked.
