# Chrome submission task for GPT-6.1 Terra

The user explicitly requested GPT-6.1 Terra computer use for Kaggle submission and
score checking, using their currently open Chrome window. You own only browser
work and evidence under runs/context_v1/browser/. Another agent owns training.
You are not alone in the workspace; do not change or revert other agents' files.

First inspect the existing Chrome competition tab for
https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation.
Use computer use / browser DOM / native visible UI. Do not use Kaggle APIs or CLI
for submission or score checking. Follow first-call CUA documentation. If browser
extension access fails, try a supported native Chrome computer-use surface.

At this initial stage, do NOT upload or submit anything. Read login status,
remaining daily submissions (if visible), and the latest submission scores.
Write the observed evidence and any screenshot paths to
runs/context_v1/browser/readiness.md and return. A follow-up message will provide
the exact validated CSV path and description. That follow-up authorizes uploading
and clicking Submit for that file; do not ask the user for duplicate approval.

On follow-up, upload only the specified file through Chrome, submit once, wait for
the final status, and capture the displayed Public Score and identifying filename,
submission time/id as available. Save runs/context_v1/browser/result.md, plus JSON
if convenient. Never report queued/pending as a completed score. Do not interact
with any unrelated draft or terminal. Report exact blockers instead of inventing
browser evidence. Preserve the user's open tabs.
