# Part (b) results

Raw results behind Table 4 of the report (Sec. 3.6), produced by `experiments/anchor_selection.py`.

- `anchor_selection/geometry.csv`: training-free metrics, 3 shapes x 5 methods x K in {64, 256, 1024} x 3 seeds, mu = 0.25 for the curvature methods.
- `anchor_selection_mu075/geometry.csv`: the same for the two curvature methods with mu = 0.75 (the value used in the report and in training).
- `anchor_selection/train.csv`: trained-model SDF error, 3 shapes x 5 methods x K in {64, 256}, seed 0, 1000 steps, mu = 0.75.

Reproduce the summary tables: `python -m experiments.anchor_selection --stage summary`.
- `anchor_selection/sigma_ablation.csv`: FPS, K = 256, seed 0, 1000 steps, with a constant initial width sigma_j = 0.1. The matching nearest-anchor runs are the `fps`, K = 256 rows of `train.csv`.
