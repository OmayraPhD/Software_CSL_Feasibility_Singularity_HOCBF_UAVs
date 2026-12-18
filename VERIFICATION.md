# Verification of the archived software and data

On 17 December 2026 the following checks were performed in a separate Python 3.12.16 environment with NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and Matplotlib 3.10.8. The archive retains the original frozen numerical files.

| Check | Result |
|---|---|
| Full original zero-uncertainty geometry script (nominal, second-order, fourth-order) | Completed; original second-order infeasibility at 4.53 s. Maximum absolute difference over archived non-timing trajectory arrays compared with the independently archived geometry results: 1.28e-7. |
| Full original disturbed GP script including retraining | Completed; all non-timing trajectory arrays shared with the archived full GP trajectory were identical in this environment. |
| GP sensitivity, integral acquisition, integral GP, conflict snapshot, true HOCBF and active rows | Executed on archived logs; numerical JSON results matched within absolute tolerance 1e-6 and relative tolerance 1e-7. |
| Two-agent relaxation and matched extended nominal | Executed; both relaxation minimum distances and matched nominal minimum distance matched the archived results. |
| Compact figure and December base plots | Regenerated successfully from the archived data. |
| December extension holdout, intersample checks and summary consolidation | Executed from stored data; numerical JSON results matched within absolute tolerance 1e-6 and relative tolerance 1e-7. |
| Full December closed-loop rerun (16 + 13 cases) | Completed on 17 December from a fresh extraction with all existing December outputs removed. All 29 trajectory NPZ files and all arrays matched exactly; every run reached 10 s. |
| December offline, full-grid LP, algebra, calibration, fresh holdout, intersample, summary and plots | Regenerated after deleting archived outputs; all 58 scientific files and three plots matched byte-for-byte. The three historical log files were not expected to be byte-identical and are retained as archived. |
| Companion video rendering | Not repeated; archived video and executable rendering source supplied. |

The full original GP run returned minimum separation 0.8951255254851658 m, minimum aggregate margin 5528.581971995121, and maximum GP ratio 0.335460685287964. The original zero-disturbance extended run returned minimum separation 0.821590 m and minimum aggregate margin 5278.600747 (as printed by the original script). All original QP runs were completed or terminated at the expected point (second-order infeasibility).

These checks establish computational traceability at the stated precision, not a proof of uniform safety, numerical integration error bounds or flight performance. Solver wall-clock times are excluded from comparisons.

The strict comparison evidence is in `verification/december_rerun_comparison.json` (per-file SHA-256 digests) and `verification/december_rerun_trajectories.csv` (29 cases, 78,029 recorded team states). Use `verification/compare_december_rerun.py` to compare another full rerun with the frozen reference. The 138,000 quarter-step evaluations are not independent trials or a validated integration certificate.
