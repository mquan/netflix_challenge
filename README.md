# Netflix Prize reconstruction

Explore the [interactive research journey](https://mquan.github.io/netflix_challenge/)
for the score timeline, recorded training-run curves, strategy decisions, and
attribution evidence. The [standalone HTML](research_journey.html) can be rebuilt
with `python3 scripts/build_research_journey.py`.

This project targets the **original Netflix Prize dataset and split**, not the
later PRML 2019 classroom contest. It implements selected BellKor-style models,
not the complete winning ensemble.

## Progress at a glance

[![Netflix Prize progress: early Probe models, blend CV and separate recovered qualifying audits crossing the 0.85725 target](assets/progress_graph.png)](https://mquan.github.io/netflix_challenge/)

The image covers September–November on a continuous RMSE scale, with faded
unpromoted screens and a separate recovered qualifying audit. Click it for the
interactive graphs and experiment evidence.

## Models trained on the Netflix ratings

The target is **0.85725 RMSE on each recovered qualifying group** using
predictions from models we trained on the Netflix ratings.

| Frozen model | Source0 RMSE | Source1 RMSE |
| --- | ---: | ---: |
| Own17x + CF96 starting point | 0.85956670 | 0.86059917 |
| Prespecified primary, including the 202-forecast neural stack | 0.85716467 | 0.85824108 |
| Prespecified comparison, omitting that stack | 0.85647508 | 0.85755131 |
| Exploratory blend using forecast contrasts with similar variance on ProbeX and qualifying | 0.85644155 | 0.85752135 |
| Cohort calibration using original Probe ratings and local forecasts | 0.85641692 | 0.85750215 |
| Conditional calibration using disagreements among our trained models | 0.85638755 | 0.85747920 |
| Calibration using the other original Probe ratings visible for each user | 0.85636747 | 0.85745497 |
| CF96 star-probability calibration | 0.85636484 | 0.85745401 |
| Increased forecast and peer calibration weights | 0.85636228 | 0.85745013 |
| Rating-session calibration | 0.85635686 | 0.85744287 |
| Session calibration plus K1 user-neighborhood correction | 0.85634077 | 0.85742070 |
| K1 plus movie and user rating profile calibration | 0.85632356 | 0.85740957 |
| Profile-calibrated K1 plus a local Gaussian process | 0.85631109 | 0.85739709 |
| Calibration using disagreement between the two neighborhood predictors | 0.85630532 | 0.85738890 |
| Rating-group context and nonlinear model disagreements | 0.85629002 | 0.85737853 |
| Calibration by user affinity for movies rated together | 0.85627007 | 0.85736613 |
| Calibration using learned user and movie factors and ratings of similar movies | 0.85624839 | 0.85735235 |
| Calibration by changes in a user’s recent movie preferences | 0.85624564 | 0.85735005 |
| User response to movie popularity and rating variance | 0.85624393 | 0.85734883 |
| Changes in each user’s rating thresholds around the query date | 0.85624000 | 0.85734633 |
| Reweighted taste, popularity and rating-threshold corrections | 0.85623969 | 0.85734615 |
| User ratings of similar movies in the co-rating graph | 0.85623632 | 0.85734211 |
| Date-dependent similarity to movies in the user’s history | 0.85623051 | 0.85733715 |
| Separate decaying weights for earlier and later ratings | 0.85622689 | 0.85733414 |
| Cosine similarity in the leading movie co-rating coordinates | 0.85622741 | 0.85733347 |
| Rating-threshold surprises from other visible ratings by the same user | 0.85622533 | 0.85732964 |
| Ordinal-peer ensemble with epoch-17 integrated factors relative to J1 | 0.85620912 | 0.85732294 |
| Epoch-17 integrated correction weighted by user and movie rating counts | 0.85618263 | 0.85729486 |
| Epoch-23 integrated correction weighted by user and movie rating counts | 0.85617901 | 0.85729118 |
| Epoch-23 ensemble with activity-weighted K1 user-neighborhood correction | 0.85618063 | 0.85729052 |
| K1 ensemble with matched J6 and J7 frequency-factor correction | 0.85617920 | 0.85728793 |
| Frequency-factor ensemble with activity-weighted J3 minus J2 | 0.85617210 | 0.85727759 |
| Regularization ensemble with rank-64 epoch-32 minus epoch-23 correction | 0.85617022 | 0.85727367 |
| Epoch-32 ensemble with activity-weighted implicit neighborhood | 0.85615750 | 0.85726189 |
| Implicit-neighborhood ensemble with a separate weight for observed same-day neighbors | 0.85615406 | 0.85725978 |
| Same-day ensemble with earlier-versus-later explicit neighbor rating residuals | **0.85614526** | **0.85724395** |

The frozen ensemble meets **0.85725 RMSE on both recovered qualifying groups**, with source1 clearing the target by **0.00000605**. The final correction compares the stars a viewer gave neighboring movies before and after the query date, after subtracting user and movie rating biases. All 2,817,131 frozen predictions were reconstructed. These are exploratory recovered-group scores. [Frozen ensemble receipt](experiments/OWN-implicit-explicit-direction-20261127.json) · [Independent verification](experiments/OWN-direction-target-verification-20261127.json)

Its parent uses a cosine similarity kernel on 16 movie coordinates. A separate correction for the direction of time achieves 0.85622689 on source0. [Cosine similarity receipt](experiments/OWN-cosine-affinity-20261127.json) · [Directional timing receipt](experiments/OWN-directional-neighbors-20261127.json)

Their common parent weights a user’s ratings by movie similarity and estimates separate corrections for ratings made the same day, within 60 days, and farther apart. [Date-dependent neighborhood receipt](experiments/OWN-dated-neighbors-20261127.json)

Its parent estimates each user’s rating bias among movies with similar co-rating profiles, accounting for how many such ratings are available. [Similar-movie history receipt](experiments/OWN-similar-history-20261127.json)

Its parent gives slightly more weight to the three most recent calibration changes. [Weight and qualifying receipt](experiments/OWN-local-calibration-weights-20261127.json)

Its parent compares a user’s local and lifetime use of the five-star scale, accounting for the movies rated. [Date-local rating threshold receipt](experiments/OWN-local-ordinal-20261127.json)

Its parent estimates how each user’s ratings deviate from the movie average across levels of popularity and disagreement among viewers. [Popularity response receipt](experiments/OWN-popularity-response-20261127.json)

The previous fit compares each user’s movie choices and ratings on the query date and in the surrounding 60-day windows with their lifetime preferences. [Recent preference receipt](experiments/OWN-recent-taste-20261127.json)

Its parent adjusts groups of earlier calibration changes and estimates how a user’s ratings of similar movies affect the current prediction. [Combined calibration receipt](experiments/OWN-calibration-peer-union-20261127.json)

A movie co-rating graph estimates which kinds of movies a user tends to rate together and how their scores differ from their average. [User affinity receipt](experiments/OWN-taste-moments-20261127.json)

For its parent, two adjustments use the dates and identities of other movies in each user’s evaluation group and nonlinear disagreements among our trained models. Both improved the development score individually and together. [Combined calibration receipt](experiments/OWN-slate-nonlinear-pair-20261127.json)

Its parent calibrates forecast errors using disagreement between the user-neighborhood and Gaussian process models, with donor ratings from separate users. [Neighborhood calibration receipt](experiments/OWN-neighbor-moments-20261127.json)

The local Gaussian process estimates rating errors using 32 movies from the user’s own history, with similarities derived from locally trained implicit movie factors. [Gaussian process receipt](experiments/OWN-profile-gp-20261127.json)

The two profile corrections account for changes in a movie’s audience and rating distribution, and for how each user uses the five-star scale. The combination improved all five development folds against either correction alone. [Profile calibration receipt](experiments/OWN-profile-pair-20261127.json)

The K1 correction uses the rating residuals of similar users. The replay matched all 1,408,395 original Probe predictions and reproduced the frozen qualifying blend. [Neighborhood receipt](experiments/OWN-k1-session-20261127.json)

The parent session calibration uses the dates and ratings in the original training history, including how many movies a user rated on the target date. [Session calibration receipt](experiments/OWN-session-moments-20261127.json)

For its parent, five development user folds favored increasing the two calibration updates. Applying the smallest of the five increases, 15.27%, improved both qualifying scores. [Calibration weight receipt](experiments/OWN-calibration-dose-20261127.json)

The star-probability and calibration-weight comparisons share the same peer-conditioned parent. That parent matches the visibility of other ratings when estimating user-level corrections and improved all five development folds. [Peer calibration receipt](experiments/OWN-peer-moments-20261127.json)

Its parent used disagreements among locally trained models to calibrate forecasts. [Conditional calibration receipt](experiments/OWN-forecast-moments-20261127.json)

The earlier cohort calibration estimates group corrections from original Probe ratings and
unlabeled target forecasts, excluding the target user's fold from the labeled
donors. A separate implementation reproduced all 2,817,131 predictions. [Calibration receipt](experiments/OWN-cohort-calibration-20261127.json)

The stable-subspace blend was the parent of this experiment. The primary and its comparison used pooled ProbeX RMSE and five
user folds to admit new forecasts before scoring frozen qualifying predictions.
Every ProbeX target had at most one visible original Probe rating from the
same user. About 80% of qualifying targets had two or more, which limits how
well the development folds test performance for those users.

Repeating the exploratory fit from its recorded inputs reproduced all
2,817,131 qualifying predictions byte for byte. The
[final experiment receipt](experiments/OWN-final-overnight-20261126.json)
records the frozen vectors, independent scores and comparison protocol.
The [input audit and training inventory](experiments/OWN-paired-overnight-20261126.json)
trace the predictions and identify 13 pairs of distinct development forecasts
that produced identical qualifying vectors. Scores use community-recovered labels.

## Historical 619-input target crossing

The target-crossing solution is a **619-input contextual ridge blend**.
Its frozen predictions score **0.85719 RMSE** on recovered source1, below
the **0.85725** threshold. Both recovered groups pass:

| Evaluation | RMSE | Rows |
| --- | ---: | ---: |
| Recovered qualifying source1 | **0.8571903481** | 1,408,342 |
| Recovered qualifying source0 | **0.8561542082** | 1,408,789 |
| Separate original-Probe development CV, 466-base NN2 | 0.8645337528 | 1,408,395 |

Source1 is **10.0063% below the historical 0.9525 reference**. This is an
adaptive audit with community-recovered labels, not official Netflix scoring
or an untouched private Test. Source group counts conflict with published
Quiz/Test counts, so their original source0/source1 names are preserved.

**Upstream attribution:** this result builds on
[gtakacs/netflix_prize](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/README.md#check-that-it-reproduces), which already reports **0.855944** in its
README example; the pinned [cross3 manifest](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/ensembles.toml) records **0.855883**.
Our corresponding source0 score is **0.8561542082**, so we have not beaten
those reported results. We reused 536 individual predictions and 77
pretrained intermediate blends. This is a reuse-based local threshold
crossing, not a new state of the art. The upstream final blend uses a different
fitting protocol; see [the baseline comparison](UPSTREAM_COMPARISON.md).

### How the upstream project improves its score

The public bank contains the outputs of a substantial modeling and ensembling
project. Its methods include:

- **Temporal factor models:** TimeSVD++ variants combine user/movie factors
  with changing preferences, daily activity effects and neighborhood terms.
  See [the temporal model implementation](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/src/tx.rs).
- **Complementary model families:** RBMs, neural predictors, matrix
  factorization and neighborhood models contribute different error patterns.
  Models can also be chained to learn residuals left by another predictor.
- **Several layers of blending:** LightGBM, neural networks and
  feature-weighted linear stacking combine base predictions with contextual
  features. Context-dependent blending is already an upstream method.
  See [the training and blending pipeline](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/pipeline-new.toml).
- **Cross-split diversity and measured selection:** the final upstream
  ensemble combines outputs from three training/development splits. Candidate
  models are judged by their incremental ensemble gain, not just standalone
  RMSE; a more accurate but redundant model can add almost nothing.
  See [the ensemble definitions](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/ensembles.toml)
  and [research notes](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/NOTES.md).

The upstream headline cross-split ridge uses an offline simulation of rounded
RMSE feedback derived from the full recovered qualifying labels to determine
its fitting statistics. Its reported score therefore uses a different fitting
protocol from our development-fitted stack. We exclude those final
qualifying-fitted ridge outputs; the 77 imported intermediate blends fit
Probe/ProbeX labels. See [the upstream ridge fitting code](https://github.com/gtakacs/netflix_prize/blob/49c9b3676e6bab90fdf77e9a2da984edbfe4fe5c/src/bin/ridge.rs#L1928).

### Our local blend and upstream foundation

The final ridge combines **619 prediction columns**, with complementary
individual predictors and already-trained nonlinear blends:

| Inputs | Columns |
| --- | ---: |
| Public individual collaborative-filtering predictions | 536 |
| Audited Probe/ProbeX-fitted public blend outputs | 77 |
| Local fitted 385-input neural blend | 1 |
| Local A2h (epochs 4–8 mean), MT3, MT8, MT1 and MH3 predictions | 5 |
| **Total** | **619** |

**613 of the 619 prediction columns are imported upstream outputs.** The
remaining six include five local history-model predictions and NN385, a
locally fitted neural blend that itself uses public predictions. Our final
solution is primarily another stacking layer over their pretrained work.
Our local contribution includes row alignment and provenance checks, local
model additions, contextual ridge fitting, and reproducibility verification.

A matched refit at the same ridge penalty shows that the six local columns
together improve recovered source0 by **0.0004328564 RMSE** and source1 by
**0.0004266784 RMSE**. The public-only stack scores **0.8576170265** on
source1. The six-column addition brings it below 0.85725. NN385 contributes
as part of this group and uses released predictions as inputs.
[Ablation and upstream comparison](UPSTREAM_COMPARISON.md#what-the-local-columns-add).

Five contexts let the weights vary with user and movie activity: a constant,
transformed user rating count, movie popularity, query date relative to the
user's mean activity date, and same-day implicit activity. The selected ridge
penalty is **alpha = 0.001**. Including an intercept for each context gives
**3,100 coefficients: 5 × (619 + 1)**. Grouped sufficient statistics and
memory-mapped prediction banks make this fit practical without materializing
the full expanded design matrix. Predictions are clipped to the 1–5 range.

The decisive matched comparison kept the individual CF columns alongside
compressed blend outputs: on the **same recovered source1 population**, the
83-input ridge scored **0.8575942364** and the 619-input ridge scored
**0.8571903481**, an observed improvement of **0.0004038883**. The fast final
step reused the preceding local work and substantial external pretraining.

**The apparent 0.86453 → 0.85719 jump is not a comparable improvement.**
PUB466 is original-Probe development CV; QUAL619 uses different qualifying
rows and production training. The records are 7h 28m apart. The final stack
also inherits upstream row crossfits, legacy epoch blending and public-Quiz
hyperparameter selection, so its development scores cannot be called
independent nested CV. Final ridge fitting excludes qualifying outcomes;
repeated qualifying audits still make the overall evaluation adaptive.

### Evidence and writeup

Independent CSV scoring and bitwise inference replay confirm the saved
prediction arithmetic. The local Netflix-format export passed exact
header, row and float round-trip checks; prediction binaries remain local.

- [Breakthrough retrospective](BREAKTHROUGH.md): what changed, why reuse helped, and what the result proves.
- [Qualifying audit trail](QUALIFYING_PROGRESS.md) and [score summary](RESULTS.md).
- [Independent scoring and inference replay](artifacts/qualifying/public619-meta/ridge-final/target-verification.json).
- [Frozen model recipe](artifacts/qualifying/public619-meta/ridge-final/report.json) and [final experiment receipt](experiments/QUAL-target-final-result-20261116.json).
- [Export verification](artifacts/submissions/netflix-0.8571903481-qualifying.txt.gz.json).
- [Intermediate experiment evidence](INTERMEDIATE_PROGRESS.md): unpromoted October and November screens.

## Development validation

The original development runs use RMSE on the held-out Probe. Local production
refits can include original Probe ratings; those runs are evaluated separately
on qualifying queries. The following commands describe the development setup.

The primary local metric is RMSE on Netflix's labeled probe set. Probe ratings
are physically excluded from the training CSR during ingestion. The unlabeled
qualifying pairs are retained only as implicit-feedback events, matching the
published BellKor definition of `N(u)`.

```sh
make download   # resumable download from the Internet Archive
make verify     # checks Netflix archive MD5
make extract
make ingest
make baseline
build/netflix eval-baseline \
  --data data/processed/netflix.bin \
  --model artifacts/baseline.bin
make time-baseline
build/netflix eval-time-baseline \
  --data data/processed/netflix.bin \
  --model artifacts/time-baseline.bin
# Advanced checkpoints (longer-running)
make svdpp-f32
make svdpp
make time-svdpp
make svdpp-seed42
make blend
```

The published checkpoints to keep in mind are:

- Cinematch: 0.9514 quiz RMSE
- BellKor time-aware baseline: about 0.9278 on its reported competition split
- BellKor timeSVD++ variants: about 0.8762–0.8914 reported quiz RMSE
- winning private test submission: 0.856704 RMSE

Probe, quiz, and private test scores are similar but not interchangeable. We
select models, epochs, and blend weights using development labels. Current
work also audits frozen predictions against community-provided recovered
qualifying labels. Multiple audits have now occurred: these are adaptive local
measurements, not an untouched private test or official Netflix scoring.
Qualifying ratings never train the models or choose their stopping epochs.

## Current implementation

- verified/resumable original-data download
- deterministic parser for all 100,480,507 dated ratings
- exact probe removal and local RMSE evaluation
- implicit-feedback CSR containing train, probe, and qualifying interactions
- regularized user/movie bias baseline
- frequency-aware temporal baseline with item time bins, user drift,
  per-user-day effects, and time-varying rating-scale effects
- SVD++ residual factorization with train/probe/qualifying interactions used as
  unlabeled implicit feedback

Local development checkpoints (probe labels excluded from model gradients,
but used for epoch selection):

- static regularized baseline: `0.98256528`
- 40-epoch temporal baseline: `0.93506871` (best observed epoch: `0.93491601`)
- 32-factor SVD++: `0.90267216` (best observed epoch: 7)
- 64-factor SVD++: `0.90079729` (best observed epoch: 7)
- 64-factor post-hoc temporal drift: `0.90055257` (best observed epoch: 5)
- 32/64-factor blend: `0.90019305`
- three-model SVD++/timeSVD++ blend: `0.89970985`

- jointly trained temporal SVD++, 128 factors: `0.89617220`
- seven-model contextual ridge ensemble: `0.89013424` development CV
- add learned item-neighborhood predictions: `0.88666465` development CV
- add quadratic blend calibration: **`0.88658149` development CV**
- add 256-factor checkpoint: **`0.88632074` development CV**
- add frozen 128-neighbor checkpoint: **`0.88584605` development CV**
- residual item kNN on every joint model, conditional RBM, denoising
  autoencoder, and a LightGBM blender with meta-features:
  `0.88040209` development CV (see `RESULTS.md`)
- cross-branch predictor bank and residual-tree blend: `0.87545342` development CV
- seven more user/movie context features: **`0.87480941` development CV**

The R5 input bank for that historical best is absent from this checkout. The
lowest currently reproducible local development result is C12 at
**`0.87477805` RMSE**, a fixed equal average of two compact ensembles using
the C1 bank plus
a conditioned RBM, a frozen DeepRecommender snapshot, and a local GP predictor
with support features, one unique kNN graph-support feature and same-day
training context. See
[GP_COMPACT.md](GP_COMPACT.md), [RBM_CONTEXT.md](RBM_CONTEXT.md) and
[SESSION_META.md](SESSION_META.md) for
the matched comparison and limitations.

The older `time-svdpp` command freezes its static model before fitting drift;
it is not a jointly optimized timeSVD++ implementation. The new `joint` command
jointly trains temporal biases, user/item factors, implicit feedback and user
factor drift. Optional per-user-day factors model short-lived preferences.

`scripts/gbdt_blend.py` needs `numpy` and `lightgbm`; `scripts/autorec.py`
needs `numpy` and `torch` (MPS is used when available). Install them in a
virtualenv; the C++ tool has no extra dependencies.
On this macOS setup, LightGBM also needs Homebrew `libomp` (`brew install libomp`).

## Joint training and reproducible experiments

```sh
make test
python3 scripts/experiment.py --name my-joint128 \
  --strategy 'Joint temporal and implicit model, 128 factors, regularization .02' -- \
  build/netflix joint --data data/processed/netflix.bin \
    --model artifacts/my-joint128.bin --factors 128 --iterations 40 \
    --regularization .02 --decay .95 --patience 6 \
    --predictions artifacts/my-joint128.f32
build/netflix eval-joint --data data/processed/netflix.bin \
  --model artifacts/my-joint128.bin --predictions artifacts/reloaded.f32
```

Experiment names must be new. Each run records its strategy, exact command,
source/binary hashes, input hashes, epoch log and output hashes in `experiments/`.
New runs also retain an actual `.source.zip` snapshot of source, runner, tests
and build recipe, so uncommitted implementations remain recoverable. Earlier
hash-only runs cannot be reconstructed from hashes alone. Major milestones
have Git tags, starting with `milestone-probe-cv-0.886665`.
Artifacts and original data remain local and untracked. Logs measure wall time,
which can include computer sleep. Models retain the best probe epoch.
`--init-model` is a warm start: it resets the learning-rate schedule, random
generator and epoch counter, so it is not an exact interrupted-run resume.
`--day-factors 128` adds about 9 GB of parameters on the original data; leave it
at zero for lower memory use.
`--frequency-factors 1` adds movie factors specific to the user's daily rating
frequency bin, as in equation 16 of the
[BellKor report](https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BellKor.pdf).
It uses `--frequency-rate .00002` and `--frequency-regularization .02` by default
and adds about 73 MB at rank 128. This component is experimental; a matched
continuation control tests its benefit. Version-3 joint checkpoints retain it,
and older version-1/2 checkpoints remain readable.

Raw prediction files are float32 columns in processed probe order. Only blend
columns from this exact dataset and row order; do not read a column while its
trainer is updating it. For example, with the recorded completed artifacts:

```sh
build/netflix ensemble --data data/processed/netflix.bin \
  --prediction artifacts/legacy.a.f32 --prediction artifacts/legacy.b.f32 \
  --prediction artifacts/legacy.c.f32 --prediction artifacts/joint64.f32 \
  --prediction artifacts/joint128-reg005.f32 \
  --prediction artifacts/joint128-reg02.f32 \
  --prediction artifacts/joint128-day128.f32 \
  --contexts 1 --predictions artifacts/recheck-b3.f32 \
  --weights artifacts/recheck-b3.weights
```

`blend_cv_rmse` fits ridge weights on four user folds and scores the fifth,
repeated for all five folds. `blend_fit_rmse` fits and scores on all probe rows.
The output column holds cross-fitted predictions; its `.fit` companion holds
full-fit predictions. Contexts let weights vary with training-history size,
movie popularity, date and same-day activity. These features contain no probe
rating values. **CV is still a development estimate:** base-model checkpoint
selection uses the whole probe. It is not an untouched final-test evaluation.

Optional `--quadratic 1` adds pairwise products of centered predictions to the
ridge blend. This captures nonlinear calibration and agreement patterns while
fitting all coefficients separately in each user fold. Weight exports include
these interaction coefficients. It costs more than the linear blend.

## Structurally different model: learned neighborhoods

```sh
build/netflix graph --data data/processed/netflix.bin \
  --graph artifacts/neighbors64.bin --neighbors 64 --history-cap 256
build/netflix neighborhood --data data/processed/netflix.bin \
  --graph artifacts/neighbors64.bin --time-model artifacts/time-baseline.bin \
  --model artifacts/neighborhood64.bin --predictions artifacts/neighborhood64.f32 \
  --iterations 12
build/netflix eval-neighborhood --data data/processed/netflix.bin \
  --graph artifacts/neighbors64.bin --time-model artifacts/time-baseline.bin \
  --model artifacts/neighborhood64.bin --predictions artifacts/neighborhood-reloaded.f32
```

This is an approximation to the learned neighborhood family, not a full
reproduction of BellKor's integrated model. Graph discovery uses training-only
bias-adjusted residual cosine with histories capped for compute. Explicit and
implicit neighbor weights are then learned on all training ratings against a
frozen temporal baseline. The graph, dataset and original temporal baseline
must accompany the neighborhood checkpoint when evaluating it.
Its success criterion is improvement when added to the existing ensemble,
not necessarily a better standalone score.
Optional `--time-decay 0.002` multiplies explicit and implicit neighbor inputs
by `exp(-0.002 * absolute_day_gap)`. This is a temporal-locality experiment;
the default zero preserves static neighborhoods. Saved checkpoints retain this
setting and old static neighborhood checkpoints remain readable.

See [RESULTS.md](RESULTS.md) for the experiment-by-experiment score log,
strategy summaries, and next-step decisions.

The current reproduction plan, including the missing R5 artifact audit and the
published-method continuation gate, is in [STRATEGY_RESET.md](STRATEGY_RESET.md).

See [ENRICHMENT.md](ENRICHMENT.md) for the dataset enrichment literature review,
local metadata/support audit, and proposed controlled experiments. This research
has not yet produced an enriched-model RMSE result.

The completed neural-history, sparse-user and session-context pilots are
described in [HISTORY_EXPERIMENTS.md](HISTORY_EXPERIMENTS.md). The date-local
variant was strongest among these three under the frozen B7 control. The final
queue state is stored in `experiments/history-queue-status.json`.

For score over time, run `python3 scripts/score_timeline.py` and plot
[`experiments/score_timeline.csv`](experiments/score_timeline.csv).
Historical timestamps have explicit provenance/uncertainty; new experiment
runs timestamp every output line. The CSV also supports elapsed time minus
recorded idle/rate-limit/timeout intervals, without assuming unknown gaps are
idle. See [timing and activity accounting](experiments/TIMING.md).

## Binary attribute representation (BAR)

The experimental `bar` command implements dense divide-and-concur RRR for
binary user attributes, followed by movie regression. It learns every
parameter from training ratings and selects its checkpoint by training error.
The full Probe is used only for final scoring. See
[the paper review and experiment results](PAPER_IMPLEMENTATIONS.md) for the
paper/source differences and why training RMSE cannot be compared with the
Netflix winning test score.

```sh
build/netflix bar --data data/processed/netflix.bin \
  --model artifacts/bar.bin --predictions artifacts/bar.f32 \
  --attributes 8 --movies 59 --iterations 1000 --threads 4 \
  --eval-every 50 --projection upstream
build/netflix eval-bar --data data/processed/netflix.bin \
  --model artifacts/bar.bin --predictions artifacts/bar-reloaded.f32
```

`--projection paper` uses the stated interval projection; `upstream` matches
the authors' projection-to-center behavior inside that interval. Replicas use
float32, and movie regression uses ridge 0.001. The default replica allocation
limit is 8 GiB (`--max-replica-gib`); the configuration above uses 3.38 GiB for
replicas, plus the dataset and other arrays. Predictions use the usual Probe
row order and remain unclipped until scoring.

## Independent local-kernel experiments

The `moonshot-local-kernels` branch adds a separate research binary using local
Gaussian-process residual inference over a frozen joint model. A six-component
frozen ensemble improves from `0.8860971552` to `0.8850493143` development CV
with the first GP family, then to `0.8842984317` with one GP combining persistent
and 30-day taste effects. Adding two residual-factor controls reaches
`0.8841835475`, with only a small additional gain. These are controlled comparisons within this branch;
the control differs from the historical B4 ensemble above.

`make test-moonshot-gp` builds the macOS Accelerate implementation and runs its
numeric and probe-label isolation tests. `make moonshot-local` builds a separate
experimental mixture of local residual factorizations. See
[MOONSHOTS.md](MOONSHOTS.md) for the research and first round, and
[ROUND2.md](ROUND2.md) for the additional bets, ablations, commands and limitations.
Predictions and copied input checkpoints remain local under `artifacts/`.

The next round tests predictor diversity and nonlinear blending separately.
The same 12-column bank reaches `0.8835714199` with a shallow neural correction.
Adding the other agent's completed RBM gives `0.8811258732` with contextual
ridge and **`0.8803262843` with neural blending**, improving all five user folds.
Epoch selection is nested inside each outer fold; base checkpoint selection
still makes these development CV estimates. See [NEURAL_BLEND.md](NEURAL_BLEND.md)
for the Netflix research, controlled comparisons, attribution and reproduction
requirements.

A fixed 50/50 average of this neural ensemble and the other branch's B6
LightGBM ensemble reaches **`0.8786685218` development CV**, beating both in every
user fold. See [COMBINED_BRANCHES.md](COMBINED_BRANCHES.md) for the comparison,
verified snapshot provenance, and experiments combining the raw predictor banks.
Combining the raw banks reaches `0.8788478728` with neural blending; averaging
that result equally with B6 reaches **`0.8782199562`**, again improving every fold.

The next retained bet is a boosted-tree correction to contextual ridge over the
same frozen union bank. Selecting tree count on inner users and refitting on all
outer training users reaches **`0.8774504869` development CV**, improving all five
folds over 0.87822. A predeclared equal average of the neural, direct-tree and
residual-tree outputs reaches **`0.8773860815`**. [ROUND3.md](ROUND3.md) records
the controls, weak user-kernel/distributional bets, and remaining research ideas.

Combining the two branches' raw predictors and stronger temporal/kNN columns
reaches **`0.8754534170` development CV** with the residual tree. Seven more
user/movie context features bring the latest result to **`0.8748094089`**,
improving all five user folds. See [ROUND4.md](ROUND4.md) and
[ROUND5.md](ROUND5.md). A separate training-only validation pilot is documented
in [HOLDOUT.md](HOLDOUT.md).

Round 6 adds multithreaded joint training and conditional RBM output biases;
six conditional RBM columns (two seeds and three hidden sizes) move the blend to
**`0.8731159148` development CV** (three LightGBM seeds; 0.8731934913 with one seed).
[ROUND6.md](ROUND6.md) states the 10%-over-Cinematch target, the full
three-stage algorithm, and the evidence for where the remaining gap must come from.

[PLAN_TO_TARGET.md](PLAN_TO_TARGET.md) is the plan for the 10% target
(0.85725 test RMSE). Its Phase 0 dress rehearsal of the final train+probe
submission ([PHASE0_REHEARSAL.md](PHASE0_REHEARSAL.md)) measured test ≈ dev CV
− 0.0074, so the development-CV target is **≈0.8646**.
