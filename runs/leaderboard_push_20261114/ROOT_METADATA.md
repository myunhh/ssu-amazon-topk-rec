# Nested metadata simulation

The provided rating_number and average_rating equal aggregates of the provided
full train.csv, not aggregates that include the real competition hidden test.
For a faithful nested simulation, define outer observed T=split0.train and
outer heldout H=split0.validation. Inner worlds G_j split T further.

At actual deployment: model-training split worlds use metadata aggregated from
full provided train F; test features also use metadata aggregated from F.
At local evaluation: inner G_j model-training worlds should use metadata
aggregated from T; outer s0 prediction should also use metadata from T.
No local outer-heldout H interaction or rating enters those two metadata columns.

This retains the two columns and mirrors the actual data availability. Existing
inner G_j frames instead use metadata from F=T+H, causing outer-target leakage.
Simply zeroing both columns is a different experiment. The count correction
still applies to its existing four observed-count columns, not these metadata
columns, exactly as the deployed recipe does. Inner-training targets can affect
the inner metadata aggregates because the analogous supervised deployment
training targets are part of F; outer heldout targets cannot.

Compare a freshly trained baseline and the previous extra-feature blocks under
this shared protocol. Do not compare their absolute scores to the historical
8778-hit leaked-reference number as if it were the same protocol. At full-train
deployment the reconstructed metadata must equal the provided values, and this
identity must be tested before exporting. Existing historical results remain
unchanged and retain their earlier scope labels.
