# Remote context-blend progress

| UTC | Phase | State |
|---|---|---|
| 2026-11-24T06:52:23Z | launch | `s3-tx300r__knn3` (control) and `s3-tx300r__knn3d` (a=0.5, τ=30) running in tmux `context-blend`, 6 Rayon threads each, ~3 GB RSS each; both phases (train_3→probe_3, fulltrain→qual) |

Next: RBM400 LR 0.015 native repackage; bank inventory (`bank.json`); blend code + synthetic tests.
| 2026-11-24T06:56:22Z | rbm400pf-lr015 | Full native repackage done: 2 parts / 1,181,260,377 B / 56 members (31 query arrays, train/fulltrain/ifeat side arrays, trace, logs, row map, 16 canonical probex+qual pairs); sources/data/binary verified against weekend plan (only `.gitignore` absent from r11 clone). Uploaded to draft release `remote-context-blend-20261124`; part01 download round-trip SHA verified. |
| 2026-11-24T06:58:14Z | knn3d | Both chains complete, exit 0, both phases (~4 min each at 6 threads, ~3 GB). Standalone probe_3 RMSE: TX300r 0.87834 → knn3 0.87607, knn3d 0.87596. Native outputs hashed in `knn3d/outputs.sha256`. |
| 2026-11-24T06:58:14Z | blend | Amendment before any comparison: inner λ_ctx split seed = 20261116+1+outer (final all-known fit: 20261116+99); inner folds reuse the outer-training cutoffs (cutoffs use no labels). Code `scripts/rcb_blend.py`, synthetic tests pass. |
| 2026-11-24T06:59:42Z | blend v1 | Done (28 s). Global 0.863340, context 0.862646 (−0.00069, 5/5 folds) → below 0.001 bar, **global primary**. knn3d incremental −0.000096 (knn3 −0.000044). λ_ctx hit grid floor 1e4 everywhere. Frozen qual vectors + knn3/knn3d native packages uploaded. See RESULTS_V1.md. Recovered audit: pending on coordinator. |
| 2026-11-24T07:00:55Z | blend v2 | Context v2 0.862355 vs global 0.863340 (−0.000985, 5/5) — misses 0.001 bar by 0.000015; global stays primary. Uploaded `rcb-blend-v2.tar.gz`. Owner decision pending. |
| 2026-11-24T16:10:41Z | decision | Owner admitted **context v2 as primary** (global = control); asked to rerun on coordinator own17 bank, and to run more knn3d chains + fresh latent CatBoost. `primary.json` written. |
| 2026-11-24T16:11:14Z | own17 bank | Coordinator not reachable from this machine; arrays only exist there. Request pushed: `REQUEST_OWN17_BANK.md`. Waiting on upload. |
| 2026-11-24T16:12:02Z | knn3d wave | Declared + launched 22 chain jobs (11 bases × knn3/knn3d) in tmux `context-blend:wave`. |
| 2026-11-24T16:15:33Z | catboost | Env ready (`artifacts/venv-cb`, CatBoost 1.2.10). Throughput pilot: 0.19 s/iter @2 thr, 0.12 @8 thr, ~1 GB RSS, thread-invariant output. Full-context closure is not on this machine; added to the coordinator request. Local tree-residual arm on bank v2 will be declared next. |
| 2026-11-24T17:12:25Z | knn3d wave | 22 jobs finished, 0 non-zero exits; logs + output hashes in knn3d/wave/ |
| 2026-11-24T17:12:33Z | bank v2 | built: bank 65 columns |
| 2026-11-24T17:13:28Z | blend bank2 | {"pooled": {"global": 0.8631551888911532, "global-no-new": 0.8631608569382332, "global-plus-knn3": 0.8631587406826176, "global-plus-knn3d": 0.8631540712961634, "context": 0.8621969850303761}, "primary": "global", "fold_gain": [0.001156432444465616, 0.0009336142341882514, 0.0008149985122022363, 0.000 |
| 2026-11-24T17:29:53Z | tree units | 15/18 units done |
| 2026-11-24T17:29:56Z | tree combine | {"pooled": {"tree": 0.8617917848309753, "glob": 0.8631551887463838, "context": 0.8621969850388445}, "tree_vs_context_gain": 0.0004052002078691608, "tree_replaces_primary": false} |
| 2026-11-24T17:32:51Z | wave pkg + results | Wave packaged: `rcb-knn3d-wave.tar.gz` uploaded (sha 4784440b…). Tree arm 0.861792 vs context 0.862197 on bank v2 (−0.000405, 5/5) — below 0.001 bar, context v2 stays primary. Final tree units crashed (qual baseline bug, fixed f66e542); rerunning only those 3. `RESULTS_V2.md`. |
| 2026-11-24T17:37:01Z | tree final | 3 final units rerun OK (785/1093/991 it). qual-tree sha cf5404f5…. Uploaded `rcb-bank2-blend-tree.tar.gz` (sha d99cf925…). primary.json: context v2 (bank v1) unchanged; bank-v2 context/global/tree listed as adaptive follow-ups. Waiting on coordinator own17 bank + latent closure. |
| 2026-11-24T19:32:46Z | own17 | Coordinator own17 assets verified (17/17 column hashes, label hash, row order). Declared rerun (non-nested caveat). Banks own17 (17) and own17x (82) built; launching v2 blends. |
| 2026-11-24T19:34:58Z | own17 blends | own17: global 0.858675, context +0.000016 (0/5). own17x (82 cols): global 0.858340 (−0.000335 vs own17), context ±0. Global primary on both (non-nested CV). Uploaded `rcb-own17-blends.tar.gz`. Recommend audit own17x-global vs own17-global. |
| 2026-11-24T19:56:59Z | lanes launched | Coordinator v2 note read. **Lane 1**: CF48 checkpoint export (replay byte-exact) → 5 jobs (3 stats + knn3/knn3d) running, then knn-25c/25m. First result: cfnade-48__knn3 probex 0.88271 vs base 0.89496. CF96 inputs missing (lane1/README.md). **Lane 2**: split_3 seed 20261124 generated + verified; TX300 arms B (split-3, seed 20261124, both phases) and C (split-3s, known phase) running. **Lane 3**: already complete (tree arm on bank v2, 0.861792). |
| 2026-11-24T20:07:00Z | lane 1 done | CF48 chains: knn3 0.88265, knn3d 0.88171, 25c 0.92910, 25m 0.89158 standalone (base 0.89496). Bank v2 blend: base 0.863155 → +all 0.862696 (−0.000459, 5/5); 25c best single (−0.000267). Uploaded `rcb-lane1-cf48-residual.tar.gz` (sha a604c510…). |
| 2026-11-24T20:35:35Z | lane 2 ETA | Measured 20.5 min/epoch (both arms, 5 threads, 16.8 GB each). C (known phase, 24 epochs) ETA ≈ 04:30Z Nov 25. B phase 1 ≈ 04:30Z, phase 2 (fulltrain→qual) ≈ 13:30Z Nov 25. Epoch 2: B 0.91676, C 0.91688 (probe_3 / probe_3s). |
| 2026-11-24T21:23:51Z | own17x full bank | X0 reproduces own17x global (717f9afa…). X1 +CF48 ch −0.000180; X2 +CF96 −0.000009; **X3 +CF96+chains −0.000209 (5/5; native −0.000564 5/5) selected**, qual 4b11dff0…; X4 ≈ X3. Uploaded `rcb-own17x-fullbank-cf.tar.gz` (sha bf0c5983…). Lane 2 TX arms running (ETA C 04:30Z, B 13:30Z). |
| 2026-11-24T22:06:04Z | 4800lm prep | Pinned tree + fresh build (tsvdx4-new 8d0ab459…); deps resolved; storage ≈4 GB (9 GB with knn-d); RBM800 + wave asset hashes listed. `run4800.sh` armed in tmux cf-lanes:4800, starts when TX300 arm C exits (≈04:30Z), guard kills only 4800lm if memory free <8%. See lane4800/PREP.md. |

## 2026-11-25T03:55Z — Lane 2 C done; 4800lm started
- C exit 0 03:46:57Z. bank+C vs bank+B −0.000019 (5/5); bank+C vs bank −0.000043 (5/5). lane2/README.md. Known package on release (sha 037c9642…).
- B in qual phase. tsvdx4-4800lm started 03:47Z (PID 41015, 8 threads); fit-PID memory in logs/tsvdx4-4800lm.fit-resources.

## 2026-11-25T17:50Z
- TX300 B done 09:07Z; qual package on release (sha 3dc518a7…). Lane 2 complete.
- 4800lm phase 1 epoch 11/27, ~71 min/epoch, single core, 34 GB. ETA phase 1 12:30Z Nov 26, phase 2 ~21:00Z Nov 27.

## 2026-11-25T22:30Z — NLPP300 prep
- REMOTE_NLPP300_HANDOFF.md: tree rcb-nlpp300 at pin, tsvdx5-new 27d17253…, data identical, qual zero. Launcher armed in cf-lanes:nlpp300 after the 4800lm package. lane-nlpp300/PREP.md.

## 2026-11-26T13:30Z — 4800lm phase 1 done
- probex 0.87698; bank v2 + base −0.000384 (5/5), + published snapshots −0.000428, + all epochs −0.000489 (known-only diagnostic). Qual phase ETA ~21:00Z Nov 27. Driver + heartbeat running.

## 2026-11-27T21:25Z — 4800lm package complete; NLPP300 base running
- 4800lm exit 0 (peak 37.1 GB); knnf/knns/diff1/knn-d all exit 0. Bank v2: +base −0.000384, +snaps −0.000428, +knnf/knns −0.000786, +knn-d −0.000822 (all 5/5). Assets rcb-4800lm-{base,parents,resid,knnd} on release (driver4d/*.assets.txt).
- tsvdx5-300 started 21:02Z: ≈9.3 min/epoch, 46 GB footprint, 88% free. ETA base both phases ≈05:00Z Nov 28; paropt/nlpp/knn3 after (paropt time unmeasured).

## 2026-11-28T04:30Z — NLPP300 chain done; 400 chain + extension queue running
- tsvdx5-300 probex 0.87646 (peak 53.5 GB), nlpp 0.87412, knn3 0.87040; bank v2 +base −0.000025, +nlpp −0.000097, +knn3 −0.000126 (5/5, post-paropt diagnostics). All four stage assets released.
- tsvdx5-400 chain started 04:21Z. Extension (driver4d/PLAN.md amendment): rbmx2-500bp→knnf running beside it; tsvdx6-300 after the 400 chain.

## 2026-11-28T04:50Z — cadence
- tsvdx5-400: ≈12 min/epoch, 60 GB footprint (+38 GB compressed), 47% free. Base ETA ≈15:00Z Nov 28; chain ≈15:15Z.
- rbmx2-500bp: ≈6.5 min/epoch, 8.5 GB. ETA both phases ≈11:00Z Nov 28, then knnf (minutes).
- tsvdx6-300 after the 400 chain: ≈3.6 h/phase by analogy with tsvdx5-300 → ≈23:00Z Nov 28.

### 2026-11-28T15:30Z — tsvdx5-400 NLPP chain complete (driver4d step 4)
- tsvdx5-400 04:22Z → 15:09Z, exit 0, max RSS 67.2 GB, probex 0.87538 (tsvdx5-300: 0.87646). paropt exit 0 (6.4 GB); __nlpp probex 0.87330 (8.8 GB); __nlpp__knn3 probex 0.87018 (5.5 GB). No guard trips.
- Bank v2 control 0.863155, cumulative (lane-nlpp400/*/table.md): +base −0.000044, +nlpp −0.000136, +knn3 −0.000161, all 5/5. Slightly better than the 300 chain (−0.000126). Paropt saw all probex labels, so the nlpp/knn3 rows are development diagnostics.
- Release assets: rcb-tsvdx5-400 (695,231,635 B, e4430ac9…a2da), rcb-tsvdx5-400__nlpp_paropt (8,342 B, b3ddd35b…fe34), rcb-tsvdx5-400__nlpp (695,768,260 B, 147c1021…ff8c), rcb-tsvdx5-400__nlpp__knn3 (13,403,947 B, 4bc17969…d989). Members: driver4d/*.members.sha256.
- rbmx2-500bp: phase 1 probex 0.89955 (best epoch 16 at 0.89673, then overfits); phase 2 at epoch 20/30 at 15:12Z. It slowed to ≈17 min/epoch while tsvdx5-400 ran. ext.sh then runs knnf, then tsvdx6-300 (8 threads).

### 2026-11-28T18:00Z — rbmx2-500bp → knnf complete (ext E1)
- rbmx2-500bp exited 0 at 17:54Z, and __knnf exited 0 at 17:55Z. Phase 1 probex 0.89955.
- Bank v2 control 0.863155, cumulative (lane-ext/rbmx2-500bp/table.md): +base −0.000222, +snap ep29 −0.000243, +knnf −0.000548, all 5/5. This is the largest gain from one parent after 4800lm (−0.000822). The RBM's diversity pays more than the extra tsvdx5 capacity.
- Release assets: rcb-rbmx2-500bp (427,791,351 B, 8ad612ed…8db4), rcb-rbmx2-500bp-parents (1,010,623,265 B, e3532311…f6818).
- tsvdx6-300 (ext E2, 8 threads) started at 17:57Z.

### 2026-11-29T04:00Z — tsvdx6-300 complete (ext E2); ext2 queue running
- tsvdx6-300 ran 17:57Z → 03:56Z, exit 0, max RSS 55.1 GB, probex 0.87738. Bank v2 (lane-ext/tsvdx6-300/table.md): +base −0.000059, +snaps ep03/12/20 −0.000097, both 5/5. That is small: Tx-family parents add little beyond bank v2 once tsvdx5-300/400 exist.
- Release asset rcb-tsvdx6-300 (1,001,926,521 B, 23a65ce6…bfec2).
- ext2 (PLAN amendment 18:38Z): rbmx2-500 phase 1 probex 0.89306; phase 2 at epoch 18/30 at 04:00Z. knnf and knn3 follow, then rbmx2-600. Expected finish ≈09:00Z Nov 29.

### 2026-11-29T07:15Z — rbmx2-500 → knnf → knn3 complete (ext2 E3)
- rbmx2-500 exited 0 at 07:04Z, max RSS 10.3 GB, probex 0.89306. knnf probex 0.89169, knn3 probex 0.88551; all exit 0.
- Bank v2 control 0.863155, cumulative (lane-ext/rbmx2-500/table.md): +base −0.000292, +knnf −0.000447, +knn3 −0.000488, all 5/5.
- Release assets: rcb-rbmx2-500 (40,189,589 B, d31ae2e7…2b88), rcb-rbmx2-500-parents (1,341,511,254 B, f9708494…1305).
- rbmx2-600 (E4) started 07:12Z, alone on the machine. ETA ≈10:30Z.

### 2026-11-29T20:20Z — rbmx2-600 done (ext2 complete); combined eval of all new packages
- rbmx2-600 exited 0 at 20:04Z, max RSS 10.4 GB, probex 0.89382, ≈13 h alone. Bank v2: +base −0.000252 (5/5). Asset rcb-rbmx2-600 (373,961,879 B, 9bc41aec…16cc1).
- Every declared queue is complete: driver4d, ext and ext2. No non-zero exits, no guard trips, no failed uploads.
- Combined eval (lane-combined/): bank v2 + all 25 new columns = **0.861608 (−0.001547, 5/5)**. RBM-only −0.000846, Tx-only −0.001020, x4800+RBM
  −0.001393. NLPP/tsvdx6 add −0.000154 on top; the nlpp arms are diagnostics because of paropt.

### 2026-11-30T06:25Z — rbmx2-400 → knnf complete (ext3 E5)
- rbmx2-400 exited 0 at 06:17Z, max RSS 10.1 GB, probex 0.89292. __knnf exited 0, probex 0.88453.
- Bank v2 (lane-ext/rbmx2-400/table.md): +base −0.000230, +knnf −0.000498, both 5/5.
- Release assets: rcb-rbmx2-400 (26,791,008 B, b7b85ea6…be63), rcb-rbmx2-400-parents (944,610,872 B, 6fe19232…ac44).
- rbmx2-300s (E6) is in phase 2 and now running alone. ETA ≈11:00Z.

### 2026-11-30T12:40Z — ext3 complete; all queues done; final combined eval
- rbmx2-300s exited 0 at 12:2xZ, max RSS 9.6 GB, probex 0.89325. knn3 0.88512 and knnf 0.88652, both exit 0. Bank v2: +base −0.000231, +snaps −0.000244,
  +knn3 −0.000305, +knnf −0.000539, all 5/5. Assets: rcb-rbmx2-300s (80,301,847 B, d4bcd9b5…f59c), rcb-rbmx2-300s-parents (1,679,847,743 B, 22d7b990…d3b5).
- Final combined eval (lane-combined-final/, 33 new columns): **0.861546 (−0.001609 vs bank v2, 5/5)**. The no-NLPP arm (clean of paropt label use) gives
  0.861649 (−0.001506, 5/5). RBM-only gives −0.000934. The RBMs overlap heavily, so rbm400 and rbm300s add −0.000069 after the first three.
- Every declared queue (driver4d, ext, ext2, ext3) is complete: 0 non-zero exits, 0 guard trips, 0 failed uploads. The machine is idle.
