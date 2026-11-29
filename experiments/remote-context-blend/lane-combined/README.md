# Combined new-package bank eval (2026-11-29)

This is the same protocol as every driver4d eval: bank v2 (65 columns) as control, global ridge λ=1000 with an unpenalized intercept, 5 user
folds (seed 20261116) fit on outer-train only, clip [1.05, 4.95], known probex rows only (1,128,164). The 25 new columns come from
`artifacts/combined-preds`, which is symlinks into the rcb-4800, rcb-nlpp300 and rcb-rbm500bp trees. Every column's probex and qual
vector is checked as float32 and finite, with hashes in `summary.json`.

Groups are cumulative, in this order: x4800 (base, epochs 3/13/21/24, knnf, knns, knn-d) → rbm500bp (base, ep29, knnf) → rbm500 (base, knnf,
knn3) → rbm600 → nlpp400 (base, nlpp, knn3) → nlpp300 → tx6 (base, epochs 3/12/20). Extras: RBM-only, Tx-only, x4800+RBM.

See `table.md`. All new columns together: **0.861608, −0.001547 vs bank, 5/5**. RBM-only gives −0.000846 and Tx-only gives −0.001020. x4800 plus the RBMs
reaches −0.001393. After those, the NLPP chains and tsvdx6 add −0.000154. The two NLPP paropt stages saw all probex labels, so every arm
that includes nlpp300/nlpp400 is a development diagnostic. This is adaptive known-row evidence. The recovered-label audit stays with the
coordinator.
