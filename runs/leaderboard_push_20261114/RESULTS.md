# Ongoing leaderboard work

At2026-11-13 17:18:25 UTC, GPT-6.1 Terra observed candidate37 complete in
the existing Chrome: **Public0.07589**, up0.00009 from candidate32's0.07580.
The account remains second; first place is0.07811, gap0.00222.
Two submissions remain, with the UI displaying reset in seven hours.
See browser/submission37.md and browser/submission37.json for the UI record.
The first-place goal remains active; this is a progress record, not completion.

Candidate37 is the equal rank blend of the new rich-text/temporal XGB bag and
the two existing augmentation components, with count0.8, calibration0.15 and
edge exponent1.5. The complete CSV construction, all20 recommendations for
all36,043 users, model predictions and hashes were independently reproduced.
SHA256:6c2d9f8f446f2282308f6543874255c558111546bee83ef489fbe08d313c3a9f.
Candidate36 was generated and validated but NOT submitted.

## Revised local protocol

The two metadata aggregates use the current root dataset: T for inner-world
training and outer-s0 prediction; F for actual deployment training/prediction.
F aggregates exactly reproduce the supplied metadata. Outer-H labels are not
present in local root metadata. This repairs that specific local information
mismatch while preserving the actual submission recipe. Reused-holdout model
selection remains; seed repetitions are not independent holdout replications.
Scores below use the fixed true denominator123,263 and calibration0.15.

| Completed local experiment | Hits | Matched difference |
| --- | ---: | ---: |
| Root baseline seed0 | 8467 | reference |
| Rich text seed0 | 8518 | +51 |
| Temporal seed0 | 8489 | +22 |
| SLIM seed0 | 8435 | -32 |
| CLIP/attributes seed0 | 8437 | -30 |
| Rich + temporal seed0 | 8580 | +113 |
| Expanded CG-union seed0 | 8473 | +6 |
| Root baseline bag3 | 8487 | reference |
| Rich text bag3 | 8512 | +25 |
| Rich + temporal bag3 | 8613 | +126 |
| Joint + neighbors seed0 | 8582 | +2 versus joint seed0 |
| Joint + CLIP/attributes seed0 | 8627 | +47 versus joint seed0 |
| Joint + CLIP/attributes seed1 | 8638 | +97 versus joint seed1 |
| Joint + CLIP/attributes seed2 | 8584 | +33 versus joint seed2 |
| Joint + CLIP/attributes bag3 | 8647 | +34 versus joint bag3 |
| Joint + hard-negative sampling seed0 | 8533 | -47 versus joint seed0 |
| Joint + CLIP/attributes + own reviews seed0 | 8605 | -22 versus image/attribute seed0 |
| Joint + CLIP/attributes + rich-Gram rates seed0 | 8644 | +17 versus image/attribute seed0 |

Joint bag paired conditional interval is[0.00043208,0.00161233]; all three
seed differences are positive(+113,+82,+110). The observed Public gain is
only0.00009 for the final blend; do not equate local component gains with
final submission gains or infer a universal transfer multiplier from one point.

Initial AlphaRec-derived model selected step550 with4,088 hits; final step600
has3,545. Its Top100 adds2,089 true pairs outside old candidates, but simple
score probes add at most11 hits to joint seed0 with mixed parity signs.
Lower-rate Alpha final step1600 has4,196 hits. These do not establish a new
ranker gain. Masked-graph best checkpoint800 has4,196 hits and final1600 has3,761.
FREEDOM-derived aux0 completed100 epochs:5,823 hits, recall0.04724045;
epoch95 had5,821, and100 was best within this pilot. Independent worlds now
train at the fixed100-epoch budget. Its raw-dot score probes against the image
bag gave+4,+17,-15 hits at weights0.05,0.1,0.2, respectively; this is weak
exploratory blending evidence, not a learned-ranker or Public improvement.
The personal-review seed0 trial completed and lost22 matched hits; it is not a
current submission candidate. Richer content-Gram rates added17 matched hits
in seed0 only. Original image/attribute deployment completed all three seeds;
its model/prediction hashes and exact mean are available, with no new upload.

The image/attribute bag's immediate-control difference is34/123263, not160:
the latter is relative to the no-extra baseline. Independent replay reproduced
all actual heldout hits and seed means; immediate-control parity differences
are+7 and+27, with conditional paired interval[-0.00017335,0.00072502]. This is
an observed small gain on a reused holdout, not a statistically established
Public improvement. Its completed local artifact audit and trace005 are saved.

At17:45UTC Terra separately checked the timeline: the competition close is
shown as December4,2026 at23:59:59KST. The remaining-hours display refers to
the daily09:00KST submission-quota reset. Two attempts still remain, and the
user's stated seven-hour work window remains the operating time constraint.
See browser/deadline_check.md for exact UI observations and limitations.

Independent evidence is in .omo/evidence/leaderboard_push_20261114/ and traces
.aris/traces/experiment-audit/2026-11-14_run01/. Reviewer model is actually
gpt-6-astra/high, same-family/provisional, not an independently confirmed
cross-family review. Browser submission/score work is separately GPT-6.1 Terra.

Update18:46UTC: additional seed0 comparisons against image/attribute seed0(8627):

| Variant | Hits | Matched difference | Decision |
|---|---:|---:|---|
| TF-IDF exact word/bigram similarities |8602|-25|Do not submit|
| Native store/taxonomy/user-mode categories |8413|-214|Do not submit; both parities negative|
| Sentinel missing values,20% negative sampling |8605|-22|Not a submission candidate|
| Sentinel missing values,all negative candidates |pending|pending|Active,300/1500 rounds|

FREEDOM fixed100 g1/g2 are complete; g3 is approaching completion. The compact
rescue cache for s0/g1/g2 is complete. Actual s0 top100 has15,586 heldout positives;
1,210,084 rows outside the old pool contain1,920 true pairs. Audit007 reproduced
all36 features for300 actual rows and validated actual labels/uniqueness/unseen
globally. No trained rescue or learned graph-stacking result exists yet.

Marqo FashionSigLIP pinned snapshot and CPU8-image smoke completed. Download of
provided catalog image URLs completed:19,543 valid images, missing IDs11391,
13965,14106,17484;396,673,319 bytes. Model recommendation benefit remains untested.
The parent FREEDOM queue is intentionally paused before its next deployment world
to allow a short image-encoding GPU interval after g3; resume it afterward.

Update19:12UTC supersedes the pending statements above:
- Dense full-negative seed0:8611, -16 against image seed0(8627).
- FREEDOM four-feature stacker:8614, -13 against image seed0; both parities down.
- Compact rescue seed0:7093 standalone. Novel-only additions at scale.5/1:
  8646/8653, respectively -1/+6 vs image bag8647. At scale1 only6 novel true
  items enter Top20. Candidate coverage did not translate to a strong gain.
- All seven FashionSigLIP feature worlds are complete. Full embedding has19547
  rows,19543 unit vectors and4 exact-zero missing rows; full MPS encoding450s.
  Actual image feature ranker is now training. No Public claim yet.
- FREEDOM full-world queue stopped after negative local stacker/rescue pilots;
  partial s1 is preserved, not a completed deployment model.

Update19:34UTC:
- Direct Fashion similarity bag3:8659 vs image bag8647,+12. Per-seed changes:
  +25,-44,+57. Both bag parities positive but conditional95%CI crosses zero.
  This is weak incremental evidence, not a clear submission priority.
- Fashion Content-Gram seed0:8728 vs image seed0 8627,+101 (.00081939).
  Conditional paired CI[.00016826,.00147052], both parities positive. Seed1/2
  confirmation is active. This is the strongest new pilot; not yet Public.
- Diagnostic only, seed0 new-minus-old hits by observed history length:
  below15:+71 (27999users),15-24:+26 (6482),25-39:+11 (1204),40+:-7 (358).
  No user-specific gating was selected from these four diagnostic buckets.
- New BGE+Fashion ID Transformer selected epoch9/12 on reused s0:5683 hits,
  .04610467. Fixed9-epoch world queue active; trained stacking not evaluated yet.
- Listing-date8-feature caches completed all7 worlds,19091 parsed dates.
  Their ranking effect is untested. CatBoost numeric72-feature pilot starts now.

Update19:52UTC: Fashion-Gram bag3 confirmed8761 (.0710756675) vs existing
CLIP/attribute bag8647, +114 (.0009248517). Seeds8728/8775/8750 compare to
8627/8638/8584, respectively +101/+137/+166. Bag parities +34/+80; conditional
95% interval[.0003020872,.0015476163], still reused-s0 selection. Full3-seed
deployment started. This is not a submitted/Public result. Actual one-world
Gram replay is being added by audit011; audit010 already replayed4096 ranker
rows exactly and independently recounted seed0. Frozen source unchanged.

Update20:07UTC: CatBoost numeric72-feature classifier1500 budget, seed0:
checkpoint500/1000/1500 standalone8636/8674/8705. Mixing50% with existing
CLIP/attribute bag8647 gives8728/8759/8746. Mixing NEW Gram bag8761 with Cat:
500trees25/50%=8774/8767;1000trees25/50%=8792/8766;1500trees25/50%=8785/8775.
Selected small fixed grid winner1000/25% gives+31 vsGram, parities+28/+3,
paired95%CI[-.00011559,.00061858], so this incremental gain is uncertain.
Audit012 independently replayed2048 actual Cat rows at all3 checkpoints exactly,
all global counts and six exact mixture arrays. No Public result for these models.
Compared with existing CLIP/attribute bag8647, selected Gram+Cat8792 is+145.

Update20:19UTC: BGE+Fashion4-interest ID Transformer selected epoch8/12:
6096/123263=.04945523 vs the single-vector selected5683. Both use reuseds0;
differentarchitecture/RNGprogression/epochselection preclude a pure causal
single-factor claim. Fixed8 g1 produced4259 vs single-vector fixed9 g1=3923,
an inner-world diagnostic rather than independent final validation. No trained
stacking result yet. FashionSigLIP text and cross13 features are complete for
local4 worlds; numerical checks pass but recommendation gains remain untested.

Update20:41UTC: trainedseed0 incremental feature pilots againstmatchedGram8728:
- Gram+listing8:8757,+29, parity+16/+13; pairedCI[-.00025715,.00072769].
- Gram+cross13:8777,+49; furtherseedconfirmationpending. Original automatic
  extra_comparison comparesagainst8627 base, whichisNOTthe isolatedcross effect.
- IDFuserKNN standalone:3268/123263=.02651242,Top1007838; no downstreamgainclaim.
Submission38 completedartifactmain=Gram bag75%+Cat1000seed0 25%, thenlegacyblend3.
Mainlocal8792; wholeCSVPublic notmeasured. It changes28094 usersets vs37,
meanTop20overlap.9458410787. Allstructuralchecks passed; audit014 independently
reconstructedall720860positions and identicalCSVbytes (terminalreportpending).

Update20:47UTC: audit014 terminal PASS for exact38 export, WARN for performance
scope. Trace014 saved. Terra attempted authorized UI submission, but Chrome
cgWindowNotFound persisted:38 remains NOT SUBMITTED, no chance consumed.
Historical last Public37=.07589/rank2, leader=.07811, remaining2; not a new check.
MI4 ranker seed0 completed8798 vs matchedGram8728 (+70); seeds1/2 running.
No-ID single-interest semantic Transformer selected29/30=6358/123263=.05158077;
ID embedding disabled, item bias retained. No downstream confirmation yet.
Higher Fashion-image Gram weight32 seed0=8703 (-25 vs original8.4=8728), so
do not promote this variant. Joint Gram+cross13+listing8+MI4four seed0 started,
reusing virtual arrays. Fashion-text+Fashion-image MI4 s0/12 running next.

20:57UTC: MI4 matchedseed1=8799 vsGram8775 (+24); seed0+70, seed2pending.
DomainFashiontext/imageMI4 completedselectedepoch6/12=6175, standaloneonly.
MI4 s1/s2/test fixed8 deploymenttrainingstarted, reusess0selected8.
Auditor015 PASS actualMI4/Cross/W32 metric+model+feature checks, WARN uncertainty
and futuremethodbindinglimitations. Trace015saved. JointpilotPID70307 remains
paused untilMI4confirmationcompletes for memory/throughput; resumeexplicitly.

21:05UTC: MI4 bag=8814, allseedgainsvsGram+70/+24/+42, bag+53. Jointpilotresumed,
no pausedjobs. Fixed Cat1000 25% + MI4bag mixture=8865/123263=.07191939186941743,
+51vsMI4bag, parity+28/+23, conditionalCI[.0000318029,.0007956960]. Against38main
8792 this is+73; notfullfinalblend/Publicmeasurement. Mixturehashcb2b3620538718ba2170d9131d8b6259fb1f33b12adffc62cecc8a6ab310a402.
Audit016 terminalPASS actualNoID/domainmodels, global6358/6175, selected29/6,
sampleCPUreplayincludinglong/missingimagehistories. Oneadjacentdomainrankdifference
at~2e-6logiterror; top100samplesexact. NoveltrueTop100=2460/2400/2333 forNoID/
domain/MI4; oraclecoverageonly. Trace016saved, NoIDdownstreamstillunrun.

21:17UTC: joint97seed0=8854, +126vsGram8728 (parity+63/+63), +56vsMI48798
(parity+51/+5; CIcrosses0). ThisaddsCross+Launch together, not an isolatedfactor.
Audit017 independently verified all MI4three-seed/bag/mix arithmetic, full metrics,
newseeds1/2+jointseed0 actual512-row inference exactly, and Crossfulls1/s2/test
values/provenance. Mixture8865 vs38main8792 pairedCI[.00010970,.00107476],parity
+36/+37, still reuseds0 and nofulllegacyblend/Public claim. Trace017saved.
MI4fullallworldsready and Crossfullready; NoIDg1/g2/g3 fixed29 nowtraining.

21:33UTC: Joint97bag=8878/123263=.0720248574 (seeds8854/8886/8811), +117 vsGram
and+64 vsMI4bag. Joint+oldCat1000 25%=8893/.0721465484, +15 vsjoint, parity+5/+10,
CI[-.00025828,.00050166]. It is+101 vs38main8792 and+28 vsMI4Cat8865. Fulljoint
three-seeddeploymentunderway. Old38releaseheld; noadditionalupload.
Namespacewrapper src/push_blend_variant.py introduced forfutureCat97 comparisons,
withoutchangingM/R. Actualsmoke_original same8893, fullmixtureSHAidentical
0740b430a6d709f6703f00495c4ec273382179173eda454338dfbd62d05dd21c.
This is storage/provenanceverification, not anewperformance result.

21:59UTC: ActualfullJoint97three-seed model+oldCat1000_25% exportedsubmission39.
SHA f77667537bcfbd6d3e0481d05c65e629afe36b0a2ba276e790f881150dce701e.
MixedrawSHA00963b99eb93508f6a28235fec294a8d55c11488c66534b71b8c551f4f0a84d6.
36,043users/20uniquevalidunseenitems. Independent020 confirmedexactbytes andall
actualmodelreplays; terminalreportpending. ThisisNOTaPublicscore. Terrareleased
oneuploadbutcurrentChromeaccessattemptfailed; receiptpending.38remainsHOLD.
NoIDinnerg1/g2/g3 completefixed29; fulls1/s2/test underway. New simpleNoID
outside-pooltopcandidate injection into20thmain slot worsened8893 at every
rankcutoff1/3/5/10/20/50/100:8889/8888/8869/8848/8798/8757/8754.
See novel_probe_noid.json; actual8893basehitvector reproduced exactly, noseen or
duplicate neuralcandidates. Rejectthisheuristic; itdoesnotdisprovelearnedNoID
featureintegration. Rounded-adaptrecommendationpilot ongoing, noresultyet.

22:03UTC: Rounded-adaptrecommendationpilot completed8829 (-25 vs actualmatched
Joint97seed0=8854; parity-27/+2, CI[-.00076342,.00035779]). Automaticloguses
olderGram8728 (+101), whichisnottherelevantadaptationcontrast. Donotpromote.
Sixfixedgamma exponents onJoint97+Cat main:0/.1/.15/.2/.3/.5 gives
8913/8899/8893/8900/8757/8157. gamma0best+20, parity+17/+3, CIcrosses0;
keep finalsubmissiongamma.15. Thisiscomponent-onlys0selection, notPublicgain.
Terra39 confirmedNOupload: oneChromeaccesscheck21:58:06UTC failed
Computer Use server error -10005: cgWindowNotFound. Aliasexacthashverified,
no currentleaderboard/quotaobserved. Audit020fullreportread/trace020saved.

22:15UTC: New101-columnranker addsNoIDfour scorefeatures toJoint97.
Seed0=8924/.0723980432 vsmatched8854, +70; parity+42/+28,
CI[-.0000093695,.00114515]. Otherseedsrunning; no bag/deployment/Publicclaimyet.
Audit021independentlyreproducedactualadapt/probes andNoIDinnerCPUfeatures,
all3worldsTop100validuniqueunseen; trace021saved. New weighted-rankexporter
standard-controlsmoke exactlyreproduced39bytes/hash. Thisisartifactverification,
notweightedblendperformance; noweightedCSVexportedyet. Proposedweights4:1:1
are exploratory; presentlegacyrecipe remains1:1:1.

22:33UTC: NoID101 allthree seeds8924/8887/8921, matched97gains+70/+1/+110.
Bag8931/.07245483235, +53vs97bag8878; parity+19/+34,
CI[-.0001043067,.0009642565]. Three trainingseedsarenotindependentholdouts.
OldCat1000_25% mixture8926/.07241426868 (-5vsownbag, parity-9/+4;
CI[-.0004412601,.0003601328]); +33vs39main8893. ThisisNOTevidenceofCatgain.
MixtureSHA0c7b16514cb0f044b5a4e8bc1e141f7739427c67a6d1b2be46d90875d667ecc2.
Cat101local1000trainingunderway; noresultyet. NoIDtestfeaturesnotyetcomplete.
NoadditionalPublicscore, noCSVafter39. Audit022scopepassed/trace022saved;
023auditingactualbag/mix/fullneurals1/s2.

22:43UTC: Actual newCat101 standalone500/1000=8900/8912. Correct mixture
withNoID101bag8931: newCat25%=8949 (+18), newCat50%=9001 (+70;
parity+37/+33, conditionalCI[.00009413197,.00104165087]). Choose50:50main,
recall.0730227237695; +108vs39main8893, not finallegacyblend/Public gain.
Vector hashes25/50:2d277544bb23d062d3322fd7fc2fa0248a4157087b74c7ebaed8937881915f93 /
0fdcf6045785b4d3756fbc045a9b9417fbd27a753edf84a538eda4e0dc387bb2.
Namespacescat101_25/cat101_50 preserve oldCat results. Audit023 fullyread/traced,
actual NoID deployment neural s1/s2/test passed; fullXGB101 active, fullCat101
pending. 39 release isHOLD in favour of selected9001 model. No newCSV or upload.

23:00 UTC: Full NoID101 XGB deployment completed (session65402 exit0).
All three checkpoints independently reproduce512-row actual inference exactly;
all9,120,590 float64 bag values equal the completed three-seed mean. All121
inputs and9 source hashes match. Mean SHA256:
244d43f6e6234ee31edc3257ec9e7683d92289b096e3ad96b3f6301a1cb2f78d.
Audit025 readiness messages record these actual checks; final report awaits
new Cat101 and actual CSVs. Cat101 full session31344 began22:58:35 UTC,
5,565,150 sampled rows and101 features; no full Cat prediction or CSV yet.
Audit024 local recipe report was fully read and trace024 saved.

23:13 UTC: Selected final full Cat101 complete (31344exit0); its actual512-row
inference exactly matches raw1000, modelSHA6ceb4196af9b48dd795b03dcde83789aaa0c351fa0206d96c891579ce778f801.
Entire main50:50 mixture SHAaf9462e18446e1a01c482b947f97da3b5392d57cf3b3dfc07fd6b41b3c8ee132
matches full XGBmean/newCat arithmetic. Standard40 and weighted41 are complete:
-40:63542f811431b60737526e85803b6d478c04e2e54f3cb1e5df88aee6d32743c9.
-41:32f990d6c938529bf20224e93d46ebbd45425440b437d1f740c6704ae1aca275.
Independent025 reconstructs every720,860 ordereditem and exactCSVbytes forboth;
all36,043 expectedusers,20uniquevalidunseenitems each. Both final branches are
actually executed. Standard-versus-weighted overlap.91693116555, changedsets32853;
this is descriptive, not performance. Audit025 fullyread/trace025saved.
Both exact files released to Terra with max2additional and23:41UTC cutoff.
No new Public result yet; earlier activation23:09 stillcgWindowNotFound.

23:14 UTC actual final execution outcome: Terra checkedChrome at23:13:40 and
receivedcgWindowNotFound.40blocked_before_upload;41not_attempted. Both uploaded
and submit_clicked=false; all current scores/rank/quota unknown. Neither new
candidate consumed a submission through this task. Original37Public.07589 is
the last verified submission result, not evidence that first place was reached.
Exact UI receipts are browser/submission40.json and browser/submission41.json.

2026-11-14 user-provided screenshot update (recorded02:54UTC, filename11:53KST):
ssu40_63542f81.csv Complete, Public0.07731; ssu41_32f990d6.csv Complete,
Public0.07821. Exact reported difference41minus40=+0.00090;41minus37=+0.00232.
The main model/probability mixture is identical; the changed final rank weights
are1:1:1 versus4:1:1. This is observed Public evidence for those two artifacts,
not proof of globally optimal weights or current leaderboard rank1. No current
rank/leader/quota appears in the screenshot. Preserve prior Terra blocked receipts
as historical; these new results were supplied by the user, not observed by Terra.
Evidence: browser/user_scores_40_41_20261114.png and accompanying.json.
User requested clean full-blend localCV weight search later; TASKS.md records
the deferred experiment and the need to reproduce all three out-of-sample members.
No new training or submission was started for this TODO request.
