# Submission result: complete

The authorized recovery submission completed with Public Score **0.07575**, which is **0.00005 below** submission 32's observed score of 0.07580. Chrome displayed `Success ssu_context35_6876f7ff.csv Complete` and the authorized description.

- Submitted once at approximately 2026-11-13 06:27:50 UTC (15:27:50 Asia/Seoul); the completed result and post-submission quota were observed by 06:28:17 UTC (15:28:17 Asia/Seoul).
- Actual uploaded filename: `ssu_context35_6876f7ff.csv`, from `/tmp/ssu_context35_6876f7ff.csv`.
- The short-path copy and original file 35 both had SHA-256 `6876f7ff446df7a64c2e6f2b6df1299a0fc6264295c62c265f4b454a2de7650e`.
- After submission, Chrome displayed: `You have 3 submissions remaining today. This resets in 18 hours.`
- Interface: the existing signed-in Chrome window through the native macOS accessibility interface. The short-path picker showed the CSV selected and Open enabled; the form then showed the uploaded filename and enabled Submit. The Submit button was clicked once.

## Initial attempt: blocked before upload

Observed on 2026-11-13 at 06:25:41 UTC (15:25:41 Asia/Seoul), using the existing signed-in Chrome window through the native macOS accessibility interface.

- Authorized file: `/Users/myunhh/orca/workspaces/DataScience/submissions/35_blend3_mix25_context_baseline_ns20_it1500_countfix0.8_calib0.15_edgecons1.5.csv`
- Local SHA-256 verified: `6876f7ff446df7a64c2e6f2b6df1299a0fc6264295c62c265f4b454a2de7650e`.
- Status: **not uploaded or submitted**. Public score: **not available**. The Submit button was not clicked.
- Before attempting selection, the visible recent submissions list did not contain file 35. Submission 32 was shown as `Complete`, with Public Score `0.07580`. No comparison can be calculated without a score for file 35.
- The form displayed: `You have 4 submissions remaining today. This resets in 18 hours.` The account button displayed `m_yunhh`.

The macOS file picker showed the exact file 35 path as selected, but its `Open` button remained disabled. Switching the file-type filter to `All Files`, reselecting the file, double-clicking it, and pressing Return did not enable or complete the selection. Attempts to use the form's drop area and paste the selected Finder file left the form unchanged. The final Chrome accessibility state showed `파일 선택: 선택된 파일 없음` (no file selected), `Browse Files`, and `(disabled) Submit`. The authorized description remained entered in the form. No screenshot was saved; these observations come from the native accessibility tree and on-screen inspection. The Chrome extension tab binding also failed with `Cannot read properties of undefined (reading 'timeoutMs')`.
