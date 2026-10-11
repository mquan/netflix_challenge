# Bayesian Stage C rehearsal

This branch extends the existing nine-column Phase 0 rehearsal with B3 and B4.
It measures how those Bayesian columns change the train-minus-P2 to full-train
gain. It does not tune A2h or alter the Round 10 B5 sampler.

The B3/B4 checkpoints contain posterior means only for their original P2 rows.
The `bayes` continuation flags `--reset-probe-mean` and `--fingerprint-data`
replay the same 32 sweeps from each frozen P2 checkpoint on two probe views:
P2 and the original probe. The source checkpoint, training ratings, implicit
events, RNG state and fixed sample count are identical. The view option checks
that only probe rows differ. The new predictions are paired Monte Carlo averages;
their sweep window differs from the original 17–160 average, so the rehearsal
also reports each column's scores for context.

`scripts/rehearsal_bayes.py` verifies all inputs, runs the four continuations,
adds the resulting columns and existing full-train B3/B4 predictions to the
core spec, and runs `rehearsal_blend.py`. It records input hashes and exact
commands in `artifacts/rehearsal-bayes/plan.json`. New files stay in this
worktree. The older checkpoint format is required, so this branch derives from
`bet-b-bayes-timesvdpp` and builds its own binary.

```sh
make
python3 -m unittest tests.test_bayes
python3 scripts/rehearsal_bayes.py --check
/Users/quan/.cache/netflix-venv/bin/python scripts/rehearsal_bayes.py --wait-for-round10
```

The first report is `artifacts/rehearsal-bayes/P0-core-B34.json`. It combines
the new 161–192 sweep P2 columns with existing 17–160 sweep full-train columns.
Its `a_minus_b` is 0.007598, close to the original core's 0.007547, but the
different averaging windows limit that comparison. The P2 Bayesian predictions
from the two windows differ substantially (RMSE of their difference ≈0.11).

`scripts/rehearsal_bayes_match.py` continued the full-train B3/B4 checkpoints
over sweeps 161–192 as well, then reblended. The completed report is
`artifacts/rehearsal-bayes/P0-core-B34-matched.json`:

| Rehearsal bank | a | b | c | a − b | c − b |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original nine-column core | 0.8834993 | 0.8759524 | 0.8757703 | 0.0075469 | −0.0001821 |
| Core + B3/B4, matched windows | 0.8804136 | 0.8729840 | 0.8727271 | 0.0074297 | −0.0002568 |

The 11-column retraining gain is 0.0001172 smaller. Applying the same Phase 0
mapping gives an offset of about 0.00717 (a − b + c − b), versus 0.00736 for
the original core. This is calibration evidence from an 11-column bank, not a
measurement of the full current 79-column prediction bank. The continuation
window has 32 posterior samples, whereas original full-train columns averaged
144 samples; matched windows remove that asymmetry between a and b, but the
resulting column noise can still change blend weights.
