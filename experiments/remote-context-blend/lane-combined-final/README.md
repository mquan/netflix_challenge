# Final combined eval of all new packages (2026-11-30)

This uses the same protocol as `lane-combined/`: bank v2 (65 columns) control, global ridge λ=1000, 5 user folds (seed 20261116), known probex rows only.
It covers 33 new columns, which adds rbmx2-400 (base, knnf) and rbmx2-300s (base, epochs 24/38/46, knn3, knnf) to the 25 columns from Nov 29.

All new columns together give **0.861546, −0.001609 vs bank, 5/5**. With no NLPP columns, the arm is free of paropt label exposure and gives 0.861649
(−0.001506, 5/5). The five RBM packages alone give −0.000934. Each RBM package is worth about −0.0005 on its own, but they overlap heavily:
rbm400 and rbm300s add only −0.000069 after the first three. Arms that include nlpp300/nlpp400 are development diagnostics. The recovered-label audit
stays with the coordinator.
