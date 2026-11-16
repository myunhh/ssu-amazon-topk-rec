# Candidate-conditioned temporal support

Test a new interaction feature, rather than repeat the unweighted daily-density
block that failed previously. For candidate i and each observed history item j:
normalize positive CG coefficient B[j,i] over j, then weight the log activity lift
of candidate i around the actual observed timestamp of j. Compute sum/max for
windows7,30,90days, with10 global-prior pseudo-counts. Only observed history
timestamps and observed item activity enter these features, never target timestamps.

The six features supplement the same45 base columns. First compare seed0 against
the completed matched sampled baseline8752hits, using identical positive/negative
rows and weights. If promising, confirm seeds0/1/2 and deploy only after comparison
against the old8778-hit component. This is one reused s0 with inherited metadata
leakage, not pristine independent validation. Public submission remains through
the authorized GPT-6.1 Terra Chrome task only, and requires meaningful local evidence.
