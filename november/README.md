# November 2026 — original numerical implementation and archived checks

The numerical files in this directory originate from the reproducibility directory of the 17 November revision, the 12 November GP sensitivity package and the separately archived original geometry and GP results. Source scripts are preserved without changes to the controller, solver, models, coefficients or seed. `original_parameters.json` is an additional export of parameters directly from that implementation.

## Reproduce from frozen data

Activate the environment specified in the root README, then run each program in a separate Python process, from this directory. The commands regenerate summaries or plots from the included data; several checks perform numerical computations but do not integrate a new original disturbed trajectory.

```sh
python make_compact_figure.py
python check_gp_sensitivity.py
python check_integral_acquisition.py
python check_integral_gp.py
python check_joint_conflict.py
python check_relaxation.py
python check_active_rows.py
python check_true_hocbf.py
python check_matched_nominal.py
python make_review_video.py  # optional, requires FFmpeg
```

The plot script generates `../compact_crossing.pdf`, a preview PNG and a numerical summary. The video script writes `../LCSS_26-1534_review_video.mp4`. The archived figure used in the camera-ready project may differ in rendering from the regenerated November plot.

## Rerun the original controllers

In a fresh copy of the directory, run:

```sh
python safety_critical_direct_h_geometry_study.py
python safety_critical_direct_h_gp_robustness.py
```

The first runs nominal direct-thrust, bounded thrust-only second-order and proposed fourth-order controllers with zero uncertainty. The second fits the original three edge GPs on a separate zero-disturbance fourth-order trajectory, then runs the disturbed fourth-order controller. Both use a 5 ms controller/integration step and a 10 s horizon; the second-order run stops at its first infeasible QP.

To regenerate the full disturbed state and input log including the quadrature data, delete only the copies of `original_gp_trajectory.npz` and `acquisition_nodes.npz`, then run `python check_integral_acquisition.py`. To regenerate the original nominal training cache, delete the copy of `nominal_training_trajectory.npz` and run `python check_gp_sensitivity.py`. To rebuild the comparison cache, delete the copy of `comparison_runs.npz` and run `python make_compact_figure.py`. Retain the supplied files for reference. Exact timing samples will not be reproduced.

## Model, uncertainty and GP settings

The mass, inertia, endpoints, gains, thrust and actuator bounds, and seed are exported in `original_parameters.json`. The simulation state is position, velocity, attitude, body angular velocity, thrust and thrust rate. Original disturbances are agent-specific affine force and torque laws:
- Inertial force: DP[i] @ p + DV[i] @ v + BF[i].
- Body torque: KT[i] @ Omega + BT[i].

The exact numerical matrices and biases are in `gp_residual_probe.py` and `original_parameters.json`, including off-diagonal terms. Indices in arrays are zero-based. The 40-component GP pair feature is the concatenation of two 20-component extended states, with each rotation stored row-major. The GP predicts the scalar fourth-order residual rather than the force or torque. Each GP is trained on 101 nominal states and one augmented state per timestamp (202 analytic labels), seed 19, with the original code drawing independent perturbations for each edge. The kernel is unit RBF with length scale 4, WhiteKernel nugget 1e-4, alpha 1e-8, normalized labels, standardized features and no hyperparameter optimization. The scikit-learn predictive standard deviation includes the nugget. The multiplier 4 (beta=16) has no assigned uniform probability level.

## Files and correspondence with the article

| Result | Data/results | Executable |
|---|---|---|
| Section V, nominal/direct thrust and torque-aware feasibility | comparison_runs.npz, geometry_study_results.npz, nominal_training_trajectory.npz | safety_critical_direct_h_geometry_study.py, make_compact_figure.py |
| Section V, original disturbed GP | original_gp_trajectory.npz, gp_robust_results.npz, check_results.json | gp_residual_probe.py, safety_critical_direct_h_gp_robustness.py, check_integral_acquisition.py |
| Eight GP fits | gp_sensitivity_datasets.npz, gp_sensitivity_results.json/csv | check_gp_sensitivity.py |
| Aggregate-margin conflict | joint_conflict_results.json | check_joint_conflict.py |
| Minimum common relaxation | relaxation_results.json, relaxation_dt_0.0005.npz, relaxation_dt_0.0010.npz | check_relaxation.py |
| Integral acquisition and integral GP | acquisition_nodes.npz, check_results.json, integral_gp_results.npz/json | check_integral_acquisition.py, check_integral_gp.py |
| Active rows and logged true HOCBF | active_row_results.json, true_hocbf_check.json | check_active_rows.py, check_true_hocbf.py |
| Matched extended nominal comparison | extended_nominal_trajectory.npz/json, nominal_video_trajectory.npz | check_matched_nominal.py |
| Archived companion video | ../video/LCSS_26-1534_review_video.mp4 | make_review_video.py |

## Data dictionary

- Time arrays `t` in seconds; positions `p` in m; `v` in m/s; `R` rotation matrix; `Omega` in rad/s; `f` in N; `q` in N/s; `nu` in N/s²; `tau` in N m. Pair quantities are ordered (1,2), (1,3), (2,3). `dist` is pair distance in m; `h` and `eta` are barrier and successive HOCBF quantities; `Gamma` or `Gamma_ext` is aggregate margin; `gamma_th` and `gamma_ext` are input row norms. `rho`, `mu`, `std`, `delta` are robust bound, posterior mean, predictive standard deviation, and analytic residual. `coverage_ratio` is abs(delta-mu)/(4 std). `qp_time` is seconds, machine-dependent.
- `y` is the flattened team state in sequential 20-component agent blocks: p(3), v(3), R(9 row-major), Omega(3), f(1), q(1). `w` is the flattened team input in 4-component blocks: nu, tau(3).
- `comparison_runs.npz` holds time and minimum-distance curves, first infeasibility metadata, and the minimum fourth-order aggregate margin. `geometry_study_results.npz` contains per-edge values and selected input/state histories, with prefixes nom_ and p4_.
- `original_gp_trajectory.npz` includes the full state and applied input histories, as well as predictions, bounds, residual diagnostics and distances. `gp_robust_results.npz` is a separately archived summary of the original GP experiment without full y/w. Their agreement is within floating-point precision.
- `gp_sensitivity_datasets.npz` contains X and Y at 202 and 402 labels per edge; 102-label models use the nested subset described in the script. Evaluation uses the fixed original disturbed trajectory (2,001 samples per edge); the common initial state is retained. The eight fits do not represent eight independent closed-loop simulations. The alternative fits change kernel, size, length scale or augmentation seed.
- `acquisition_nodes.npz` contains 6,000 Gauss quadrature nodes and weights over held-input intervals, with h, reference eta4 and analytic truth arrays. The latter is for checking, not for acquisition. Integral GP training uses 37 overlapping 1 s windows (stride 0.25 s); simulated noise of standard deviation 0.01 affects squared-distance data only, while other states and inputs remain exact. The overlapping-window covariance is included. Predictions are scored using analytic residuals on a separate nominal log (common initial state retained). No integral-GP closed-loop claim.
- `relaxation_dt_*.npz`: records columns are t, Gamma, minimum common slack, achieved eta4, h, minimum auxiliary bound slack; y and w contain logged states and inputs; lower_bound contains the computed separation-bound quantity. This is a separate 1 s, two-agent zero-disturbance stress test with 0.1 N m torque limit. The simultaneous joint-conflict snapshot uses 0.2 N m and is not a trajectory.
- The active-row diagnostics depend on numerical tolerances; they do not prove constant-rank hypotheses over a neighbourhood. The original paper's safety guarantee remains conditional.

The separately archived original GP tests and the December independent validation have different disturbance families and posterior variance conventions; do not combine their coverage ratios as if from one protocol.
