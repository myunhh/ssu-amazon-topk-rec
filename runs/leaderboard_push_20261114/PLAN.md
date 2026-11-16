# Leaderboard push, 2026-11-14

User explicitly requested continuing experiments toward regaining first place.
Do not end a work cycle merely because a small feature pilot was negative.
Keep the observed best submission37 while building stronger candidates.

1. GPT-6.1 Terra checks the live leaderboard and quota through existing Chrome.
2. Train rerankers on the union of existing candidates and CG top100, with the
   same candidate construction in inner training worlds and outer evaluation.
   Keep matching controls and separate candidate coverage from final ranking.
3. Continue structural experiments and evaluate complementary model blends.
   Do not require a single noisy s0 interval to exclude zero before a justified
   exploratory submission; state uncertainty and use limited quota deliberately.
4. Train selected configurations on full deployment worlds, validate the actual
   CSV, and have Terra submit through Chrome and observe the Public result.
5. Update the experiment queue from actual findings. Local improvement is not
   equivalent to achieving first place; only the live leaderboard can establish it.

Environment remains the validated local Python3.13 .venv, Mac MPS and CPU.
No new paid compute or external training data is implied. Existing raw data,
frozen features, checkpoints and past results must be preserved. All new
interaction features use each world's observed interactions; inherited metadata
leakage is explicitly tracked rather than called clean validation.

At 2026-11-13 16:41 UTC the user specified three submission opportunities in the
next seven hours. The first planned submission is the rich-text plus temporal
model if its three-seed result remains positive. The next two are reserved for
structural models and a result-informed final blend. No Public gain is assumed.

Current queue at 16:57 UTC:
- root-fixed baseline bag3 completed: 8,487 hits. Rich-only confirmation process
  15784 is temporarily SIGSTOP-paused after seed1, to prioritize the joint model.
  Resume it with SIGCONT after joint validation frees a CPU slot.
- joint rich/temporal seed0 +113 and seed1 +82 versus matched baseline seeds;
  seed2 is training. Full deployment bag3 is also training.
- full CG candidate-union training completed seed0: +6 hits, insufficient as the
  leading submission candidate. Coverage alone did not become ranking gain.
- AlphaRec-derived first pilot completed600 steps, best checkpoint550:4,088
  hits; top100 includes2,089 positives outside old candidates. A lower-rate,
  lower-temperature pilot is running to1600 steps; one GPU job at a time.
- user-neighborhood features are complete for s0; inner worlds are preparing.
  The s0 retriever found1,235 positives outside old candidates; final ranking
  benefit is untested. New src/push_extra.py joins verified extra matrices.
- hard-negative sampling and masked semantic-graph reconstruction are coded
  and unit-tested, but not trained. Their claims remain proposals. The graph
  reconstruction removes targets from both graph edges and user text means.

Completed seed0 checks and Alpha CPU preflight are independently recorded at
.omo/evidence/leaderboard_push_20261114/variants-alpha-audit.md. The actual
reviewer is gpt-6-astra/high, same-family/provisional. Ongoing runs are excluded.

Update at17:11 UTC:
- Joint bag3 completed8,613 vs8,487 (+126); seeds independently+113/+82/+110.
  Exact audit: .omo/evidence/leaderboard_push_20261114/completed-bag-methods-audit.md.
  First planned upload is its deployment blend3; full training is in final seed.
- Rich-only confirmation was resumed and completed8,512 (+25); no process
  remains intentionally paused. Joint remains preferred over rich-only.
- Alpha lower-rate1600-step pilot completed (final4,196 hits). Original selected
  Alpha score multipliers gave at most+11 joint-seed0 hits, with mixed parity
  signs; no submit or full-world Alpha training follows from this weak probe.
- Neighbor feature caches g1/g2/g3/s0 complete. Joint+neighbors seed0 training
  started. Denoising graph MPS10-step smoke passed and1600-step pilot is active.
- FREEDOM-derived implementation and CPU tests are ready; frozen text/image
  graph prepared. MPS training must wait for the denoising GPU run to finish.
  Sources src/freedom_model.py and src/freedom_trial.py explicitly record
  frozen feature tables, missing-image handling, CPU sparse propagation and
  larger batches as adaptations from the official implementation.

Update at17:49 UTC:
- Submission37 was accepted through GPT-6.1 Terra's Chrome computer use:
  Public0.07589, second behind0.07811. One of the user's three opportunities
  has been used; two remain. The UI's hours refer to the daily00:00UTC quota
  reset, not competition close (shown December4,23:59:59KST). Preserve the
  user's seven-hour work window from16:41UTC; aim to use the remaining two
  opportunities on selected candidates before23:41UTC, not spend them early
  on tiny seed0 gains.
- Image/attribute extension completed all three seeds:8627/8638/8584 and
  bag8647, versus joint8613. Actual full-data bag training is running.
- Hard-negative sampler lost47 hits to matched joint seed0; neighbor features
  added2. Neither is a current submission candidate. Denoising graph best4196
  and final3761 also failed to establish a useful structural improvement.
- FREEDOM-derived aux0 training is running toward100 epochs. Its score is
  still increasing (5363 hits at55); complementary ranking gain is unmeasured.
  Aux0 reduced the one-epoch smoke time from33 to11 seconds with comparable
  first-epoch hits. This is an implementation choice, not a final quality claim.
- Rich-Gram caches completed g1/g2/g3/s0. Before ranking, the new positive
  support count is converted to a fraction of observed history length, avoiding
  an uncorrected new count feature across thinning levels. Its ranker is active.
- Own-review features use only each world's observed reviews for both user and
  item profiles; all four local-world caches completed. A matched ranker is
  active. This tests personal review information beyond product review means.
- A full-row XGB control is implemented but unrun: it removes the20% negative
  sampling approximation while retaining unit weights and identical trees.
  Run after current CPU jobs free enough memory. All new source/cache hashes
  are separate from the existing training artifacts.

At17:52UTC image deployment PID28088 was temporarily SIGSTOP-paused to
prioritize the personal-review and rich-Gram validation jobs and FREEDOM.
At17:55UTC the complete seed0 model, predictions and seed0.json were verified
present. The process was then terminated to release compressed memory from
starting seed1. It is no longer paused or running. Resume later with the same
push_runner command (seeds0,1,2 --deployment); seed0 will be hash-checked and
reused. Do not edit its source. Limit subsequent heavy CPU training concurrency.

Update at18:15UTC:
- FREEDOM s0 completed100 epochs, best/final5823 hits versus5821 at95. Freeze
  100 rather than expand the epoch search. A single sequential GPU queue is
  training g1,g2,g3,s1,s2,test via src.freedom_sequence; g1 is around85/100.
  Session24728, parentPID31671; log freedom_worlds100.log, durable status at
  freedom/bge_clip_drop80_aux0/sequence_status.json. Do not launch another GPU
  job. Build final_dot_features for finished worlds with src.vector_features.
- s0 graph dot features and direct blend probes completed: +4/+17/-15 against
  image bag for weights.05/.1/.2. True-GT/checkpoint/vector lineage has been
  independently reproduced. Learned reranker gain still unmeasured.
- Own-review ranker lost22; rich-Gram rates added17 in seed0. These do not
  justify spending a submission opportunity alone. Lexical TF-IDF catalog
  Gram and four local-world feature caches completed; ranker is unrun.
- Native full-row XGB was stopped before completion at around18:11UTC after
  about12 minutes with no100-round callback. Actual sample showed active
  histogram work, roughly11GB physical footprint, mostly waiting threads,
  and uint32 non-dense histogram indices. This was a resource-limited stop,
  not a negative model score. Preserve its incomplete directory and logs.
- New src/push_dense.py explicitly imputes NaNs to-1e6 in train and inference.
  This is a changed model representation, not a numerical-equivalence fix.
  A matched20%-sampling pilot is running first (session6789, PID33345,
  dense20_screen.log). Only consider dense full-row training after its result.
- Original image deployment resumed with all three seed IDs at18:12UTC;
  seed0 is hash-reused, seed1 is training. Session74260, PID33356,
  image_deployment_resume.log. No intentionally paused process remains.
- Fixed postprocessing check completed: joint/image bag without calibration
  8564/8604, calibration.15 8613/8647, adapted edge.15+1.5 8608/8651.
  New content gain remains+43 after the adapted edge; this still covers raw
  components, not all three actual final-blend members.
- User-facing methodology/proven-vs-unproven record: METHOD_REPORT_KO.md.
  Image/review audit trace005 is saved; trained-FREEDOM audit is finishing.

Update at18:25UTC:
- Dense20 completed8605 vs original-image seed0 8627 (-22); it is not a
  submission candidate. Full dense sampling remains a distinct optional test.
- FREEDOM g1 completed100 and its final-dot cache is complete; g2 is training.
  Trained-s0 audit passed numerical lineage/GT checks with selection WARN;
  complete trace006 is saved. No trained-stack gain has yet been measured.
- Lexical features are complete; the matched image+lexical seed0 ranker is
  active (session67315). Image deployment is finishing seed2.
- src/push_categories.py adds catalog-only store/department/midpath/leaf codes
  (rare catalog groups below5 map to0) and observed-world user modal department.
  Native XGBoost categorical semantics, training/prediction serialization and
  observed-only modes passed two actual tests. Pilot is ready, not run yet.
- A second structural test will give FREEDOM's top100 its own compact reranker,
  using graph/text/image/time/metadata features, and measure whether its novel
  candidates rescue true items without displacing more old hits. This avoids
  assuming that higher candidate coverage itself improves final ranking.
  Predeclare new-candidate probability scales0.5 and1.0; report both and the
  displaced/recovered hit counts. Do not submit an unmeasured coverage claim.

At18:39UTC FREEDOM queue parentPID31671 was SIGSTOP-paused while its g3 child
continues training. This prevents s1 from starting immediately after g3, reserving
the next GPU interval for a new frozen image encoder. It does NOT pause the g3
training process or the overall task. After the image encoding completes, resume
the queue parent with SIGCONT31671 to train s1/s2/test. Do not leave it paused.

Fashion image experiment: pinned Marqo/marqo-fashionSigLIP revision
c56244cc94f92419e8369fa71efdaf403b124ce8, official OpenCLIP model weights only.
Extra packages are isolated in fashion/vendor; existing venv packages unchanged.
Source images are ONLY MAIN/first large or hi_res URLs from provided metadata,
downloaded with per-item URL/hash receipts. Download is active(session42644).
Model snapshot downloaded(session76212); CPU8-image smoke is active. GPU encoding
must wait until g3 completes and no freedom_trial child remains. Its effect on
recommendation has not been measured. No externally sourced interaction dataset.

Update18:50UTC:
- g3 completed100 epochs. All local FREEDOM final-dot and rescue feature caches
  are complete. Graph-feature reranker seed0 is now active, freedom_ranker.log.
- Fashion download completed19,543 valid/4 missing images. CPU8 and MPS32 actual
  inference passed; first8 CPU/MPS vectors differ at most8.20e-7 (cosine>=.99999988).
  Full MPS encoding active(session37912), around1600/19547. It is the ONLY GPU
  job. Parent31671 remains intentionally stopped; resume when encoding ends.
- Dense-full seed0 training active(session73651), around700/1500. Do not start
  a third heavy CPU training job. Next waiting job is src.push_rescue --seeds0.
- Categorical pilot completed8413 (-214 vs matched image seed0); excluded.
  Lexical pilot8602(-25); excluded. Original image deployment bag3 is complete.
- All user submissions unchanged: one used, two remaining, bestPublic.07589.

At18:55UTC dense-full PID38878 was SIGSTOP-paused around900/1500 to prioritize
the active native graph-feature ranker PID40573 (session26274). Concurrent jobs
slowed to about207s per100 dense rounds and81s per100 graph rounds; graph quality
is the priority. Preserve the in-memory dense model and resume PID38878 with
SIGCONT after graph ranker completes. Two intentionally paused parents now:
31671(FREEDOM sequence, resume immediately after image encoding), and
38878(dense-full training, resume after graph ranker). Do not leave them paused.

At18:57UTC full FashionSigLIP MPS encoding completed19,547 rows in450s, with
four exact-zero missing rows. Session37912 exited0. FREEDOM parent31671 resumed
with SIGCONT and will train s1/s2/test. Fashion image-feature caches for local
s0/g1/g2/g3 are now building on CPU (fashion_features.log). Dense38878 remains
temporarily paused until graph ranker completion; graph now700/1500 and about
14s per100 rounds, confirming that serialization removed memory contention.

Update19:01UTC: graph-feature seed0 completed8614 vs image8627 (-13); no full
graph-feature ranker or bag confirmation is selected from this negative pilot.
Dense-full38878 resumed(SIGCONT) after that completion. Rescue compact ranker
seed0 now active(rescue_ranker.log). Fashion local4 feature worlds completed;
deployment s1/s2/test features are building. Next CPU priority after a slot frees:
image-base plus fashion seven features, label fashion via push_extra. No process
is intentionally paused now. FREEDOM s1/s2/test sequence continues provisionally
while the novel-candidate rescue outcome is measured.

Update19:12UTC: full-negative sentinel ranker completed8611 (-16 against matched
image seed0). Rescue seed0 completed7093 standalone; novel-only union scales.5
and1 yielded8646(-1) and8653(+6) against image bag8647. These do not justify a
FREEDOM deployment. Owned parent31671 and s1 child41598 were terminated with
SIGTERM; completed g1/g2/g3 and partial s1 artifacts are preserved. No paused
process remains. Fashion seven-feature ranker seed0 is active(session14208),
and visual Content-Gram feature construction is active(session86737).
Next GPU experiment: existing bidirectional masked-set Transformer, replacing
MiniLM-only item features with frozen BGE-large-rich plus FashionSigLIP; same
128-dimension/two-layer architecture. It is a feature-source experiment, not a
new Transformer mechanism. Select epoch on reused s0, then fix that epoch for
g1/g2/g3 and deployment worlds before fitting a matched stacker.

Update19:20UTC: Fashion direct-image pilot8652 (+25 vs image8627, parity+25/0).
Its seed1/2 confirmation is active(session9898). Visual-Gram local4 caches
completed; its seed0 ranker active(session41770). New Fashion+BGE Transformer
s0 completed12 epochs: selected epoch9,5683 hits(.04610467); same inference
reproduced5683. Fixed9-epoch g1/g2/g3/s1/s2/test queue is now active. It is the
only GPU job. Full worlds remain provisional until the local stacker improves.
Reviewer009 is auditing full fashion artifacts and Transformer preflight.
Queued CPU candidate: CatBoost1.2.10 symmetric depth6 numeric classifier on the
same72 features and matched20%-negative weighted sample. Isolated vendor install
and quantized NaN smoke passed. Its thread_count quantize keyword was rejected
in smoke and removed before training. Do not start as a third heavy CPU job.

Update19:28UTC: direct Fashion seed1=8594 (-44 vs image seed1); seed2 still
training. Do not select from seed0 alone. Audit009 completed full image/hash and
seven-cache checks plus6907 actual feature rows, PASS for those artifacts;
Transformer preflight WARN: its reusable top100 artifact is not checked on the
cache-hit branch. Independently verify top100 hashes before using them. Existing
frozen source was not changed. Trace009 recorded actual GPT-6-Astra/high.
New lightweight listing-date caches are active(session86469), all7 worlds.
They use provided Date First Available plus observed-world timestamps only;
8features include missingness and inconsistent-date fractions.2 unit tests passed.
The old optional content code was not present in the current45 base features;
do not label this a newly invented data field. Numeric CatBoost awaits a CPU slot.
GPU queue later: no-ID semantic Transformer wrapper src/fashion_noid.py,30-epoch
s0 pilot, after current attention queue. Older MiniLM no-ID experiment reached
.047581 vs base.044539; the new BGE+image no-ID hypothesis is not yet tested.

Update19:50UTC: Gram seed1=8775 vs original CLIP/attribute seed1=8638,+137;
seed0 was+101. Seed2 is near1500 rounds, session83483/PID47619. All7 Gram
feature worlds now complete; deployment builder session24212 exited0.
Direct Fashion7 bag8659 is only+12 and is lower priority. Its run9898 ended.
CatBoost72-feature seed0 active session7899/PID48399, around1200/1500.
External blend control lock is catboost_blend_control_lock.json (exact existing
CLIP/attribute bag path/hash, verified before inference); source remains frozen.
ID Transformer queue session31282/PID45998 has all4 local worlds and s1 done,
s2 training done/scoring, test remains. Only GPU job. New s0 Top100 has14903 true,
1394947 novel rows/2119 novel true; z correlation with old attn=.90706. Coverage
is not evidence of improved final rankings. Parent explicitly verified top100 SHA.
Local4 bundles gram_launch and gram_attention are ready (sessions45272/79778 ended).
Next CPU priorities: finish Gram bag, start its full3-seed deployment, then
Gram+listing pilot and Gram+attention pilot as slots free. CatBoost completion
will free the second slot. New density-weighting pilot src/push_covariate.py is
implemented but unrun (two weight tests passed); use only available CPU slots.
Queued GPU pilots after current ID queue: fashion_noid --interests4 --use-id
--epochs12 (s0), then default no-ID --epochs30 (s0), then fix selected epochs for
worlds only if useful. Wrapper source now frozen before first training; method
receipts record variant, source and checkpoint/feature binding. Actual CPU multi-
interest and no-ID smoke passed. Audit011 is active, including actual s0 Gram
fit/reconstruction, trained attention replay, variant and density preflight.
Still only submission37 used; quota2. Plan next actual upload around21:00UTC,
last before23:41UTC, chosen from completed evidence. Goal1st remains unachieved.

Update20:02UTC: Gram full3-seed deployment active session15602/PID58747,
seed0 complete and seed1 training. CatBoost validation completed all1500:
standalone500/1000/1500=8636/8674/8705; its50% blends with existing base bag
are8728/8759/8746. New fixed25/50% mixes against Gram bag8761 run in session
25537 via src/push_model_blend.py; candidate/source/model hashes are guarded.
Gram+listing pilot session3543/PID59641 is preparing combined features.
All seven ID-Transformer feature worlds completed; original queue31282 closed.
GPU now four-interest ID variant s0,12epochs, session56107/PID59630.
Audit011 complete WARN, no new blocking defect; actual Gram numeric replay and
attention checkpoint replay passed within measured tolerances. Trace011 saved.

Update20:07UTC: Gram+Cat grid completed; best1000trees/25%Cat8792 vs8761,+31,
parities+28/+3 but pairedCI includes0. Completed raw scores all provenance checked.
Cat1000 full-data twin is next CPU deployment after Gram3-seed finishes.
Launch PID59641 is intentionally SIGSTOP-paused during combined-feature setup
to reduce shared-memory pressure. Resume withSIGCONT when Gram deployment ends;
do not leave it paused. Full Gram PID58747 now seed1 nearlydone; oneheavyCPUonly.
GPU MI4 s0 stillrunning, best6096 at8/12. Next GPU: FashionSigLIP catalog text
encoding (same pinned public model, tokenizer pinned41f5757), then fixed selected
MI4 inner-world training, then no-ID30epochpilot. Tokenizer downloaded; CPU8-item
text smoke active45722. New text/cross13 feature scripts and imageweight32 Gram
variant wrapper are implemented but untrained/unbuilt. These are hypotheses,
not validated gains. Preserve current sources once artifacts bind their hashes.

Update20:19UTC supersedes process state above: Gram deployment all3seeds and
exact mean completed(session15602 closed). Launch59641 resumed and around1100
rounds; no pausedjobs now. Cat1000 fullF deployment active71421, around300rounds.
MI4-ID s0 selected8/12,6096; g1 fixed8 completed4259; g2/g3 queue8183 active.
Text19547x768 MPS completed113s, CPU8diff9.6858e-7/normerror1.7881e-7.
Cross13 features local4 and gram_cross bundles complete(58193/31035 closed).
Parent256 actual cross rows maxerror9.5367e-7; reviewer2452rows also pass.
NextCPU afterlaunch: gram_cross seed0, then Gram+MI4 once localworlds complete,
then covariate pilot. Original Gram+IDAttention bundle remains ready but lower
priority than strongerMI4. Imageweight32 Gram4world build remains queued, notrun.
NextGPU afterMI4locals: no-ID30epochpilot, then Fashiontext+image MI4 pilot12
via new src/fashion_domain_attention.py (ruff passed, nottrained). Old LambdaMART
top/mean/pairwise already tried in rr_v2 and weaker than pointwise control;
do not reintroduce as a new untested method.
Browser blocker20:10UTC: Terra native cgWindowNotFound and Orca Accessibility
not-granted; extension canonical reset/getTab stilltimeoutMs failure. User has
one async request to unlock/showChrome/checkpermission. No further submissions.
Last successful leaderboard observation17:45UTC:0.07589 rank2, leader.07811,
quota2. Treat as historical until Terra can read it again. Continue training.

Update20:41UTC: submission38 CSV CREATED, NOT SUBMITTED. SHA256
cbc9ce2ac6e21309edfdd9aa8d00c73ba1018614a3dd5932e6c3e9f11df63b15;
short alias/tmp/ssu38_cbc9ce2a.csv matches. Exactfilename is in TERRA38.md.
push_release.py pins legacy/raw/source/test-cohort inputs before and afterexport;
release38.log and model_blends/.../deployment/release_completion.json exist.
Audit014 preliminary says all720860 ordered recommendations and CSV bytes exact,
actual fullmodels replay1024rows exactly; await/read terminalreport and save trace
before releasing TERRA38 task. Browserstillblocked; userasyncrequestpending.
Terra's distinct browser-doctor foundno-cli/noextension; isolated claimTab works
but read-only observationfails evenwithdocumentedtimeout. No morechances used.

Currentjobs: No-ID s0/30epochs GPU18052/PID67267 (best6186 at19 as lastseen);
Gram+MI4 seed0 CPU53434 finishingprediction; imageweight32 local4features33280
completed, new virtual-frame seed0 ranker95763 juststarted. No pausedjobs.
Crossseed0 complete8777 vsGram8728,+49; Launch8757,+29, parity+16/+13, CIcrosses0.
NextCPU: Crossseeds0/1/2 confirmation; Gram+MI4 outcome then jointfeatures pilot;
covariatepilot stillunrun. NextGPU afterNo-ID: fashion_domain_attention s0/12,
then usefulfixed-worldvariants. MI4localg1/g2/g3 allfixed8 completed(8183closed).
New src/push_virtual.py reads existing feature arrays perbatch, avoids duplicate
20GB joint caches. It preserves W.Iterator/sampling/1500eta.02 training and guards
all feature/upstream/method identities. Parent512 real85-column rows matched
flatGramCross exactly with both countmodes and exact savedXGB predictions.
Ruffpassed; source nowfrozen before95763. Generic export supports its standard
manifest/model paths. Fullfeature integration audit stillneededbeforeclaim.
New user_neighbors.py s0-only IDFuserKNN diagnostic3268/123263,Top1007838;
no innerworlds/ranker/deployment, lowerpriority. Crosslocal4+gram_mi4 bundles
complete. Diskaround40GBfree; prefervirtualtraining for future combinations.

Update20:51UTC. Audit014 terminal received/read fully and trace014 saved. Terra
released38 and checkedChrome once, failedcgWindowNotFound; no38upload,2chances
still unused since37. User unblock question remains pending; no API workaround.
Audit015 running on virtual trainer + actual MI4/Cross/W32 and new Cat wrapper.
MI4seed0=8798(+70vsGram), parity+12/+58, CI[-.00000627,.00114205]. Cross+49,
parity+13/+36, CI[-.00017869,.00097374]. W32=8703(-25),notpromoted.
ActiveCPU: MI4confirm0/1/2 session88437/PID69467; joint virtual Gram+Cross+Launch+
MI4seed0 session18015/PID70307. GPU: DomainFashiontext/imageMI4s0/12 session91954/
PID69910. NoID30s0 completedbest6358@29, featuresready; former18052closed.
GPUqueue afterDomain: provenMI4 full s1/s2/test fixed8, thenNoIDg1/g2/g3 fixed29.
CPUqueue: jointoutcome -> confirmifgood; then Covariatepilot and new Catvirtual
joint1000 (preflight/512rows exactsmokepassed), fullCrossfeatureswhen slotavailable.
New src/push_cat_virtual.py binds wrapper/V/C source and method directly into
original Cat manifest; V.Frame feature values matched oldCat all72columns on512
rows bothcountmodes. Catstillmaterializesfullsamplematrix; no streamingclaim.
Original C localcontrolautooutputs are not matchingGram/MI4 contrasts; separately
evaluate samefeatures/control. Wrappernotyettrained. Allotherfrozenmodulesunchanged.
NovelTop100 diagnostic(no reranking): IDattn adds2119trueoutsideoldpool, MI4 adds2333,
NoID adds2460. NovelTop20true197/277/242 respectively. Candidatecoverageonly, not
finalgain; rescuework lowerpriority than supportedfeatures. No extratrainingstarted.

20:55UTC resource adjustment: paused owned jointpilotPID70307 viaSIGSTOP after
100rounds; concurrent8-thread learners plusGPU slowed MI4 from~25s/100 to65s/100
and jointfirst100 took96s, with4.2GBswap. Resume this exact PID after MI4confirm
88437 completes; do not forget it. No artifacts changed or processes killed.
GPUdomain12 finishes shortly, then MI4 full fixed8. One active heavyCPU until
confirmationdone. Subsequent CPUheavy jobs sequential unless memoryallows.

MI4confirmation completed:8798/8799/8792, bag8814. MatchedGram8728/8775/8750,
bag8761: deltas+70/+24/+42, bag+53. Resumed jointPID70307 viaSIGCONT after
confirmation88437 completed (around21:04UTC); no pausedjobs remain. Started
input-bound MI4bag + oldCat1000 fixed25% localmixture check. GPU MI4full s1done,
s2/testremaining. Next heavyCPU dependsjointoutcome: confirmifaboveMI4; otherwise
covariatepilot. Do not starttwoheavy8-thread fits together: measuredthroughput
degraded roughly4x and recoveredwhenonepaused.

21:15UTC: MI4 s1/s2/test fixed8 training+features complete(session71288closed),
testmetricnullcorrectly; source/checkpointmethodlinksreadyforfinalaudit. Cross
full s1/s2/test also complete76970closed. Alljointdeploymentfeatureinputsready.
GPU now NoID g1/g2/g3 fixed29, logfilefashion_noid_local_worlds.log.
CPU jointconfirmation0/1/2 session71699/PID74456 ongoing, seed0=8854 vsGram8728
(+126),vsMI48798(+56). MixedMI4bag+Cat25 is8865, so jointstillmustbeatthisafterbag
andmatchingCatmixture before promotion. Next CPU Catvirtualjoint1000 then
covariate/strongcandidatefulltraining as remainingtimeallows; no twoheavyfits.
Currentdeadline23:41UTC;2h26left, stillonly37submitted,2chancesunused.

21:28UTC: Joint97 confirmationcomplete8854/8886/8811, bag8878, +117vsGram8761,
+64vsMI4bag8814. Matchedseedgains+126/+111/+61. Fulljoint3seeddeployment started
session8189, gram_cross_launch_mi4_deployment.log. Localjoint+oldCat1000fixed25%
checksession65584. Allrequiredfullfeatureinputsready. NextCPU Catvirtual97pilot,
then itsfullfitifhelps; Covoriginalweightedpilotdeferredafterdomain diagnostic.
Covprepareonly92184completed, domainparityAUC .9995653/.9995659; topgaincg_npos
49-56%, user_len/ease_npos and episodic zscores. Countfix fractional-grid artifacts
are a plausible confound, not established useful shift. Source100k g1 probe96.281%
ratiofloor, weightCV.245; no actualweightedrecommendationfit/gainclaimed.
Newpreparewrapper src/push_covariate_prepare.py frozen, originalP unchanged.
Browserinventorydiagnostic found Finderalso cgWindowNotFound; no nativewindows
accessible, cannot determine lock/minimize state. No38upload. Revoked future38
release to avoid spendinga chance onoldercandidate while newbest trains; Terra
awaits newlyaudited39 release. Keep38validfallback, donotdelete. Twochancesremain.
GPU NoIDg1 finishing29+features; g2/g3next. ProposednextGPU domainMI4g1/g2/g3fixed6
onlyifdeadlinebudgetpermits, thenselectedsemantic fullworlds. Maintainbest39ready
beforelastminute; finalchancefor bestlater model.

21:43UTC budget/diagnostic update. Audit018readfully/trace018saved; allMI4full
features andcorrectfactoryCPUnumericreplayspassed, alltestTop100unseenvalid.
OriginaldomainAUC was mostlycount-grid sensitive: frozenclassifierroundingtarget
3counts gives .7710/.7498, but thatwasnotarefit. New src/push_adapt.py prepared
separate rounded-domainclassifiers with actualrefitAUC .9872928/.9846656. It rounds
ONLY domainfeaturecounts (sourcealreadyinteger); mainrecommendationfeaturesstay
unchanged. Domain72columns mappedbyname fromV.Frame; OOFparityratio weights;
allweightingmodels/identity/source paths directly bound intomainmanifest via
BoundFrame. Prepareonly37288completed; weightedrecommenderstillUNRUN. Unitround
nonmutation/other-columnpreservation smoke andruffpass. Audit019preflightactive.
NextCPU afterfulljoint+release39: one roundedadaptjointseed0 screen (matched8854),
then Catvirtual97pilot1000 iftime. Iflargegain, selectconfirmation/deployment;
do notrunoriginalunroundedweightingjustbecauseAUCwasnear1.
GPU NoIDg3ongoing, thenNoIDs1/s2/test fixed29 immediately. Drop optionaldomainMI4
inner/full queue for deadline headroom; its6175standalone remainscompletedonly.
FinalnewNoIDfeaturepilot/confirmation prioritised whenlocalworldsready; weighted/
Cat branches mustnotpush finalauditpast23:30UTC. No pausedjobs, no UIrecovery.

21:59UTC: Joint97 deployment3seeds finished and release39 exported. CSV SHA
f77667537bcfbd6d3e0481d05c65e629afe36b0a2ba276e790f881150dce701e,
alias /tmp/ssu39_f7766753.csv. Audit020 reviewer confirmed actual512-row replay
all3models, fullmean/mix arithmetic and exact720860 recommendations/CSVbytes;
terminalreport beingfinalized. Terra39 explicitlyreleased foroneupload only;
currentattemptagainfailedChromeaccess, finalbrowserreceiptpending.38stillHOLD.
Audit019read/trace019saved. Roundedadapt Joint97seed0 session98966 active,
matchedcontrol8854; noresultyet. NoIDg1/g2/g3 fixed29+featurescomplete; full
s1/s2/test fixed29 session50671 active. NextheavyCPUafteradapt: NoIDintegration
pilot Joint97+NoID4 (101cols), thenconfirmifimproved or Cat97pilot1000 iftime.
New light NoIDoutside-pool replacement probe completed: all7cutoffs decrease
main8893, -4/-5/-24/-45/-95/-136/-139hits. Rejectsimpleinjection. Thisdoesnot
measurelearnedfeatureintegration, which remainsplanned. src/push_novel_probe.py
ruffpasses; reportnovel_probe_noid.json bindsinputs, denominator123263.

22:03UTC: Roundedadapt pilotcomplete8829 vsmatchedunweighted8854 (-25;
parity-27/+2; CI[-.00076342,.00035779]); rejectfullfit. NoID101featurepilot
session33562 nowpreparing/fitting, logjoint97_noid_validation.log. NoIDGPUfull
session50671 s1epoch21, s2/testnextfixed29. Gamma maincomponentprobe fixedsix
values0/.1/.15/.2/.3/.5 gave8913/8899/8893/8900/8757/8157. Best+20CIcrosses0,
wholelegacyblend notmeasured; keep actualsubmissiongamma.15. Source
push_gamma_probe.py ruffPASS. Audit021active actualadapt/NoIDinner/probes.
Audit020terminalread/trace020saved. Terra39 singleattempt21:58:06UTC returned
cgWindowNotFound; notsubmitted/noquotaused. ReceiptunderR/browser, notrootbrowser.
Remaining2chances, noactivebrowserretry. NextCPU NoIDconfirmationifimproved,
then Catvirtual97pilot1000 as timepermits. Finaldeployment/auditby23:30UTC.

22:15UTC: NoID101seed0 completed8924 vsmatched97seed0=8854 (+70;
parity+42/+28, CI[-.0000093695,.00114515]). Confirmation0/1/2 session44450,
PID84448/logjoint97_noid_confirmation.log; original33562closed. NoIDfull50671
s2epoch16+, testnext; likelyready~22:36. Afterconfirmation: Catvirtual1000pilot
with bestfeatureblock (101ifNoIDbagimproves, otherwise97), thenNoIDfullXGBand
newCatfull onlyifmixtureimproves. OneheavyCPUfit atatime; finalauditby23:30.
New src/push_rank_release.py frozen: mainrank4units,legacy1each (2/3,1/6,1/6),
unchangedmain-distributionremap/calibration/edge. --verify-only session3151
completed standardunits1 exact39SHA, noCSVcreated. Controlreceipt under
rank_weighted/00963b99eb93_w4/control.json. Preparedexploratoryfinalchance
option; weightedfinalblendhasNOcleanlocal/Publicgainmeasurement. Alwaysrequires
standardcontrolmatch andactualfinalCSVindependentauditbeforeTerra. Audit022
active actualNoIDpilot+weightedexportpreflight. Audit021fullyread/trace021saved.
No newbrowserretry;39validreleasedbutnotuploaded,38HOLD;2chancesunused.

22:33UTC: NoID101 validation confirmation COMPLETE. Seeds8924/8887/8921,
matched97 gains+70/+1/+110; bag8931 vs8878 (+53, parity+19/+34,
CI[-.0001043067,.0009642565]). Session44450closed. OldCat1000_25% mixture8926,
fivebelowownbag; do NOT claimoldCatbeneficialonnewmodel. Mixturelog
joint101_oldcat_blend.log, session92975 (likelycomplete, checkbeforeclosure).
Catvirtual101 pilot1000 is ACTIVE session74135/PID86842; labeljoint101,
logcatboost_joint101_validation.log, iteration500/1000 at22:33, ETA~22:37.
It usesallfive roots (Gram,Cross,Launch,MI4,NoID); output
catboost_virtual/joint101/fashion_d6_it1000_seed0/validation. NoIDGPUfull50671
nowtestepoch26/29, s1/s2complete; expectalltestfeaturesready~22:36.
Start NoID101full3seedXGB assoonCatfitends andtestsemanticreceiptcomplete,
notwhileCatfitactive. Then fullnewCat onlyifactualnewmixtureimproves.
IfCatdoesnothelp, existing src.push_export(group,mix1) supportsXGB-only
mainandstandardrankblendCSV. Frozen push_rank_release requiresaCat-style
release; do NOTfakeaCatrecipeorchangefrozencode. ForXGB-only fallback use
existingexporter andindependentlyauditbothactualfiles; singlemainisalsoa
possibleexploratorylastchance, withnoPublicguarantee.
Audit022fullyread/trace022saved. Audit023active actualNoIDbag/oldCatmixture
ands1/s2neuralfullfeatures; testnotyetcompleted. No newCSVafter39 yet.

22:43UTC FINAL MAIN RECIPE: NoID101 XGBbag3 50% + newCat1011000 50%
=9001/123263=.0730227237695. NewCat25%=8949, ownbag8931, oldCat25%=8926,
39main8893. Select variantcat101_50; no more grids/models planned.
Selected local path is model_blends/cat101_50/
rich_temporal_preference_joint97_noid_virtual_cat/validation. Cat local path:
catboost_virtual/joint101/fashion_d6_it1000_seed0/validation.
All NoID full neural features complete,50671closed; audit023 checked actual
s1/s2/test replay/buffers/ranking constraints. Report fullyread, trace023saved.
Catlocal74135closed. Main101fullXGB ACTIVE session65402/PID88480, log
joint101_deployment.log; seed0 iteration1100 at22:43. FullCat101 NOT STARTED.
Start it after lastXGBseed fit finishes, overlapping only its prediction/hash.
Command same five roots/labeljoint101/iterations1000/seed0 plus--deployment;
PYTHONPATH=R/catboost/vendor:$PWD. Expected fullCat directory:
catboost_virtual/joint101/fashion_d6_it1000_seed0/deployment.
Release standard CSV through push_blend_variant --variantcat101_50 --group
rich_temporal_preference_joint97_noid_virtual --cat-dir NEWFULLCAT
--iterations1000 --fraction.50 --deployment --export. Then push_rank_release
on that new release-dir with --main-units4. Require independent actual full
models/mean/mix and exact BOTH CSV verification before Terra upload release.
Audit024 active on actual newCat local checkpoint and matched25/50 mixtures.
50%blend session94858 printed9001; close when done. Frozen rank exporter was
preflight-checked022, but future actual weightedCSV still requires full audit.
39 release REVOKED/HOLD22:41; Terra informed with no UI retry.38alsoHOLD.
Only37submitted;2chancesunused. Deadline23:41UTC, aim files/audit by23:20-30.

22:50UTC: audit024 fully read and trace024 saved; actual newCat prefixes and
all local25/50 mixture probabilities/hits match. Selected9001 result remains
conditional on reuseds0. Local50% blend94858closed. FullXGB seed1 active.
Audit025 prompt written; existing reviewer preparing bounded read-only final
model/CSV reconstruction, with completion notifications to follow. FullCat
still pending. No model/source changes or new exploratory grids are planned.
Terra's documented fresh-Chrome-tab recovery22:45 failed with timeoutMs;
readiness_newtab.md records no upload/no current quota/score observation.
Original leaderboard tab remains listed, but usable page/window access is
unavailable. The earlier user technical-unblock question remains unanswered.
Old38/39 remain HOLD. New audited standard and weighted files are the intended
last two attempts if Chrome access becomes usable within the work window.

22:59UTC: Full NoID101 XGB bag3 COMPLETE, session65402exit0. All three seed
receipts, mean raw_0.npy and completion.json exist. Reviewer carried exact
seed0/1 replay forward and is checking actualseed2/all-rowmean now.
NewCat101full started22:58:35UTC, session31344, logcatboost_joint101_deployment.log.
Same five roots, labeljoint101,1000trees,seed0,--deployment; one heavyfit only.
After Cat completion run the frozen variantcat101_50 exporter, then mainunits4
weighted exporter; both actual CSVs require audit025 before Terra release.

23:09 UTC: Full Cat101 complete (31344 exit0), model and saved probabilities
independently replayed exactly on512 rows. Standard exporter86949exit0 created
40_blend3_rich_temporal_preference_joint97_noid_virtual_it1000_cat50_countfix0.8_calib0.15_edgecons1.5.csv,
SHA63542f811431b60737526e85803b6d478c04e2e54f3cb1e5df88aee6d32743c9.
Weighted exporter81175exit0 created
41_rankmain4_rich_temporal_preference_joint97_noid_virtual_cat50_cf08_cal015_edge15.csv,
SHA32f990d6c938529bf20224e93d46ebbd45425440b437d1f740c6704ae1aca275.
Its standard-control bytes exactly match40. Reviewer independently matched all
ordereditems/bytes of40; actual41 verification and final025report pending.
Aliases /tmp/ssu40_63542f81.csv and /tmp/ssu41_32f990d6.csv are hash-identical.
No active training or export job remains. Neither new file has been uploaded.
Terra asked for one ordinary macOS Chrome activation recovery, if not already
tried, followed by native computer-use observation. No upload release yet.

23:13 UTC: audit025 terminal report fully read; trace025 saved. All four actual
tree-model replays, complete mean/50:50 mixture, source/feature/candidate hashes,
and both actual CSVs'720,860 ordereditems/exactbytes PASS. Performance WARN is
selection/generalization scope, not an artifact blocker. Final41SHA is unchanged.
TERRA_FINAL.md RELEASED for at most two additional submissions:40first,41only
if not rank1 and quota/time remain. User authorization already covers this.
Terra is handling the released task; current UI access/score still unknown.
No new training/export/testing is needed absent a changed artifact or defect.
Deadline remains23:41UTC. Source/model/CSV files stay frozen.

23:14 UTC: Terra's actual final access check23:13:40 returnedcgWindowNotFound.
submission40.json records blocked_before_upload, noformaction/upload/Submit.
submission41.json records not_attempted because40access blocked. Both aliases
were hash-verified; no new score/rank/quota was observed. Only37was submitted
by this task. All independent implementation/training/export/audit work is
complete; browser access requires the already-requested user/external fix.
Do not treat repeated identical UI errors as useful progress or send duplicate
permission questions. Resume exact released TERRA_FINAL task if access restores
before23:41UTC; no new source/model/CSV edit or training is necessary.

23:18UTC: Two automatic goal continuations revalidated the same native window
blocker at23:16:16 and23:18:09. Both current Terra turns are terminal/idle;
no upload/Submit or new score occurred. GOAL_BLOCKER.md records the three
consecutive goal-turn audit. Independent work is complete and the same external
condition prevents the requested final state; blocked threshold is now met.
Preserve exact40/41 and TERRA_FINAL.md for a user/external access recovery.

2026-11-14 11:53KST user screenshot:40Complete/Public.07731 and41Complete/.07821.
Earlier blocked upload task is superseded; do not duplicate either submission.
Current rank/quota are not shown. User explicitly asks to put localCV weight
tuning in TODO and run it later. TASKS.md is the current deferred task source:
first reproduce clean full-blend local predictions, then tune outer rank weights,
hold internalXGB/Cat50:50 fixed initially, confirm with additional holdouts.
No new experiment, browser submission or timed automation starts now.
