# Submit exactly one validated CSV through Chrome

The user explicitly requested that GPT-6.1 Terra handle submission and score checking
by computer use in the Chrome window already open. This is the authorized follow-up
to TERRA_TASK.md. All models and exports are complete; `submission_manifest.json`
contains the completed validation and hashes.

Submit exactly this file once:

`/Users/myunhh/orca/workspaces/DataScience/submissions/35_blend3_mix25_context_baseline_ns20_it1500_countfix0.8_calib0.15_edgecons1.5.csv`

Expected SHA256:
`6876f7ff446df7a64c2e6f2b6df1299a0fc6264295c62c265f4b454a2de7650e`

Description:
`context_v1: weighted negative20 bag3 1500; first component 75% old +25% new, existing rank blend and calibration`

The file has 36,043 unique users, 20 unique valid unseen items each, and zero seen
interactions. It changes the Top-20 set for 3,942 users compared with submission 32.
The new component was not superior locally; this single submission measures its
actual Public effect. Do not submit file 34 or any other file in this follow-up.

Use the existing signed-in Chrome competition page and its native or browser UI.
The previous Chrome extension binding failed, while native accessibility worked.
Do not use a Kaggle CLI, HTTP endpoint, browser page network request, or API to upload
or retrieve results. Local file reads/hash checks are allowed.

Before uploading, verify the exact local path/hash and the current form/quota.
Check the existing submissions list to avoid duplicating this filename. Select the
file, submit once, wait for completion, and read its actual displayed Public score.
Do not report a pending row as a completed score. If the submission already exists,
read its result instead of submitting again. If blocked by login, quota, or an error,
record the exact UI state and stop without using another service access method.

Record evidence in `runs/context_v1/browser/result.md` and `result.json`:
timestamp/time zone, exact submitted filename, UI submission status, Public score,
remaining quota if displayed, actual interface used, and comparison with prior
submission 32 (0.07580, recheck if visible). Capture a screenshot if supported and
useful; otherwise quote the relevant accessibility observations. Do not edit
training, evaluation, CSV, or other agents' files. You are not alone in this workspace.

Stop when the completed Public score or a concrete external blocker is recorded.

## Authorized UI recovery attempt

The first UI attempt did not upload anything or consume a submission. The coordinator
made a short-path copy of the exact same validated bytes:

`/tmp/ssu_context35_6876f7ff.csv`

Its SHA256 is also
`6876f7ff446df7a64c2e6f2b6df1299a0fc6264295c62c265f4b454a2de7650e`.
Use this path in the Chrome native file picker as the same authorized single
submission. If successful, record its actual displayed short filename and map it
to original file 35 in the result. There is still authorization for only one
successful submission of these bytes.

Try the short path via the native file picker's Go to Folder navigation. Inspect
the file type/actual selection and use a physical coordinate click if accessibility
row selection has not selected the file. If CUA selection remains unreliable, the
orca-computer-use skill at `/Users/myunhh/.agents/skills/computer-use/SKILL.md` is an
available documented computer-use fallback; read it before using it. All upload
and score retrieval must still use visible Chrome UI under GPT-6.1 Terra. Do not
change macOS security settings or use Kaggle API/CLI. Preserve the first failure
evidence when updating result.md/json with this recovery outcome.
