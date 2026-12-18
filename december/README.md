# December 2026 — independent additional numerical validation

This is the additional numerical campaign, separate from the original three-quadrotor November implementation. At the time of this campaign the original files were not in the working directory. They have now been recovered and are included in the separate `../november/` directory. The December source code and frozen outputs have not been recalibrated or replaced. The December disturbance family is explicitly defined in the model and stored coefficient JSON. It is not the November disturbance.

## Reproduce

Use the root Python environment. Run in a copy of the complete archive. To inspect the existing outputs, run the root `verify_results.py` and open CSV/JSON; no integration is needed.

For a full independent campaign rerun, execute in the following order:

```sh
cd LCSS_validation_v2
python validate.py
python audit.py
python staggered.py
python plot.py
cd ../new
python extend.py
python guard_check.py
python intersample.py
python gp_holdout.py
python consolidate.py
```

Each script runs in a separate process. `finish.py` is only a historical recovery script for interruption after the first nine entries (ring6_zero); do not run it after a complete validate.py. Run `staggered.py` only once after validate.py, since it appends rows to the summary. `extend.py` and `guard_check.py` may take time; `extend.py` accepts indices 0–10 to run selected tasks. Preserve the sibling directory names: extension scripts load the v2 configuration and trajectories.

## Results and interpretation

- `LCSS_validation_v2/offline.csv/json`: broad-state and local perturbation tests, including amplitude changes, new coefficient seed, nonlinear force, and broader training. 3000 independent broad team states yield 9000 edge evaluations; 977 local perturbed states yield 2931 edge evaluations. Geometry separation is required, not the full initial HOCBF conditions. The 202-label GP broad baseline gives 86.97% envelope coverage (1173 errors outside 4 sigma, 1063 violations of abs(delta) <= abs(mu)+4 sigma). The 2x condition gives 65.31% coverage; broad 1000-label training gives 99.72% at baseline. These are sample statistics, not uniform probabilities.
- `LCSS_validation_v2/closed_loop.csv/json`: 16 closed-loop runs with 2001 samples each. Heterogeneous and staggered GP cases correspond to reported separations 1.044, 1.072 and 0.929 m. Synchronized zero-disturbance fourth-order-filter exchanges with four and six agents can block, and small numerical undershoots are not suppressed. The recorded nominal comparator here uses extended thrust tracking, not the separately archived direct-thrust controller of November.
- `new/closed_loop_v3.csv/json`: 13 additional cases (46,013 sampled team states), including broad/calibrated/mixed training, step refinements and numerical guards. The mixed test minimum 0.894700645 m is a different result, not a reconstruction of November's 0.895125525 m. Numeric guards 5 and 150 m²/s⁴ were exploratory additions, not part of the article's controller. Simulations show conditional feasibility and tracking outcomes only.
- `new/intersample.csv/json`: 138,000 quarter-step interior evaluations, three per interval. Numerical RK4 in double precision recovers stored endpoints; evaluated interior violation samples and true eta4 are retained. Exact held-input quadratic thrust extrema are evaluated. Zero-force uncertainty chord bounds use M=f_max(1/m_i+1/m_j) in the inequality ||r-r_lin|| <= M dt²/8; numerical endpoints are not validated exact endpoints. Thus the chord calculation is conditional, not a rigorous certificate. No unknown-disturbance intersample guarantee.
- `new/fresh_holdout.csv/json`: fresh 5,000-state holdout for broad and mixed GPs, six conditions per model, fixed calibrated multipliers from separate 3,000-state set. Training and evaluation sets are distinct; edges within one state are dependent. Guard of 5 gives positive sampled separation but negative interior-evaluated eta4; 150 gives positive eta4 at the evaluated points in the two cases. Both symmetric cases block.

After a complete rerun, compare it with the unchanged reference archive using the provenance script from the reference repository root:

```sh
python verification/compare_december_rerun.py /path/to/rerun_repo /path/to/comparison_output
```

Use the pinned environment for strict byte equality. Small cross-platform floating-point differences may occur. The 17 December comparison evidence is in the root `verification/` directory.

## Parameters and data conventions

The exact initial/final positions, vehicle masses, inertia diagonals, reference intervals and staggering schedules are in `LCSS_validation_v2/config.json`. The exact diagonal disturbance coefficients and biases for seeds 217 and 218 are in `disturbance_coefficients.json`; `model.py` specifies the force/torque law, scaling and 0.05 N componentwise sinusoidal force extension. Each scenario begins at hover with identity attitude, zero velocities and thrust rates. The bounds are f in [1,25] N, abs(nu) <= 100 N/s² and abs(tau component) <= 2.5 N m. Complete graphs are used. RK4 and controller period both change in the step refinement. The normalized input QP uses SLSQP with LP fallback; actuator and thrust bounds are retained. No recursive feasibility or continuous-time validation follows from these checks.

GP settings: standardized 40-component pair features, normalized labels, RBF length 4, training Gram diagonal nugget 1e-4 and regularizer 1e-8. December uses latent posterior standard deviations. Trajectory training: 101 base states plus one augmentation per base, seed 19; broad: 500 base states, seed 20261211 plus 500 augmentations; mixed: 500 broad plus 101 trajectory base states plus augmentations. Calibration seed 20261212; holdout seed 20261213; fresh holdout seed 20261214. Local and first broad test generation seed 20261210. Original data are retained even when the coverage is poor. Calibration maxima are not uniform confidence levels.

NPZ arrays:
- `z`: samples × agents × 20, ordered p(3), v(3), R(9 row-major), Omega(3), f, q.
- `edges`: zero-based agent indices.
- `log` columns: t; minimum pair distance; min f; max f; max abs nu; max abs torque; aggregate LP margin (NaN if not evaluated); common slack; minimum true eta4; minimum true eta0–eta3; max prediction error/(multiplier × sigma); indicator of at least one actual residual-bound violation; instantaneous RMS position tracking error; minimum QP collision constraint slack including relaxation. For no-GP runs, coverage fields are not applicable (stored zeros).
- `new/*.npz` additionally includes `w`, applied held inputs (nu, tau_x, tau_y, tau_z) for each agent. The last logged input is not integrated.
- Aggregate LP evaluation is sampled every 0.1 s except for the baseline `audit.py` full-grid 2001-point check and LP fallback. The sampled primal constraints are checked separately at control instants. `cross3_zero_gamma_full.npy` records the all-grid baseline LP. `algebra_check.json` records the input-affine check at 100 states. The CSV and JSON files preserve metrics, including tracking errors and failures. Archived logs document the original run sequence and need not be regenerated.

The v2 baseline was checked for agreement with the November zero-disturbance fourth-order results at the reported precision; it is not the original code. No new controller is proposed by this additional campaign.
