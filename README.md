# Feasibility and Singularity in High-Order Safety-Critical Control for Quadrotor UAVs
## Software and numerical data

Omayra Yago Nieto (Universidad Politécnica de Madrid, Spain; [ORCID](https://orcid.org/0009-0008-9783-922X)) and Leonardo J. Colombo (Centre for Automation and Robotics, CSIC-UPM, Spain; [ORCID](https://orcid.org/0000-0001-6493-6113)).

Companion software and numerical data for the article of the same title, accepted for publication in IEEE Control Systems Letters in December 2026. Package version 1.0.1.

This repository contains the original numerical implementation and records recovered from the November 2026 revision, and a separate independent set of additional numerical tests conducted in December 2026. The latter uses a different, fully specified disturbance family and a distinct numerical implementation. It must not be used as if it were the original disturbed experiment.

## Contents

| Directory | Contents |
|---|---|
| `november/` | Original three-quadrotor model, direct-thrust comparator, second- and fourth-order filters, GP training and disturbance model; original trajectories, datasets, sensitivity and integral-GP checks, aggregate feasibility and relaxation checks, and plotting/video scripts. |
| `december/LCSS_validation_v2/` | Independent model, scenarios, disturbance coefficients, 16 simulated trajectories, broad-state GP tests, summaries and plots. |
| `december/new/` | 13 additional numerical runs, fresh holdout analysis, step-refinement and intersample checks. |
| `figures/` | Numerical comparison plot from November and figure file used in the camera-ready LaTeX project. |
| `video/` | Archived November companion video; its generation script and source trajectories are in `november/`. |
| `requirements.txt` | Python dependency versions. |
| `verify_results.py` | Fast verification of reported numerical values against the frozen data (does not integrate the plant). |
| `verification/` | Full December rerun comparison, SHA-256 evidence for 58 scientific files, and per-trajectory verification. |
| `SHA256SUMS` | SHA-256 integrity hashes for the archived files. |
| `CITATION.cff` | Citation metadata for the software release. |
| `.gitattributes` | Preserves the original file bytes across Git checkouts, including line endings required by SHA-256 integrity checks. |
| `LICENSE.md` | License applicability by material type. |
| `LICENSE-MIT.txt` | Complete MIT license text for Python source code. |
| `LICENSE-CC-BY-4.0.txt` | Complete Creative Commons Attribution 4.0 International license text for the remaining original research material. |

## Installation

Download the [release archive for version 1.0.1 (tag `v1.0.1`)](https://github.com/OmayraPhD/Software_CSL_Feasibility_Singularity_HOCBF_UAVs/releases/tag/v1.0.1) and extract it, or clone the [GitHub repository](https://github.com/OmayraPhD/Software_CSL_Feasibility_Singularity_HOCBF_UAVs) and check out the same tag. Retain the directory structure and open a terminal in the repository root. Python 3.12 is recommended (the November validation used Python 3.12.14; the December rerun used Python 3.12.16). Install the pinned direct dependencies in an isolated environment.

**macOS/Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python verify_results.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe verify_results.py
```

For the remaining commands on Windows, activate the environment using `.\.venv\Scripts\Activate.ps1` if permitted, or use the environment's Python executable with the appropriate path to the repository's `.venv` directory. The computational environment used for the archived verification is described in [VERIFICATION.md](VERIFICATION.md). Windows and macOS instructions are provided for convenience and have not been independently tested here.

FFmpeg must be installed separately only to regenerate the MP4. A single BLAS thread is recommended for numerical reproducibility and to avoid oversubscription. The verification script checks the integrity manifest and key numerical values without integrating the plant. In macOS/Linux, the manifest can also be checked using `shasum -a 256 -c SHA256SUMS`.

The frozen results can be inspected without re-running all simulations. Run simulations in a **copy** of the archive: scripts write output files into their own directories, and rerunning may replace cached files or plots. Results can differ slightly across processors, floating-point libraries and optimizer versions; solver timing is machine-dependent. The historical November LP routine uses SciPy's deprecated legacy interior-point method; the pinned environment retains it. Do not silently substitute another solver if comparing exact historical values.

## Reproducing the original study and supplementary checks

From the repository root, enter `november/` before running the commands in [november/README.md](november/README.md). That document provides precise commands, variables, data conventions and mapping to the article. The exact force and torque coefficient arrays (including off-diagonal entries) are available in `november/gp_residual_probe.py` and in a machine-readable export, `november/original_parameters.json`. The two independent data records for the original disturbed experiment agree to numerical precision.

Key frozen numerical results:

| Experiment | Recorded value |
|---|---:|
| Original direct-thrust nominal minimum pair separation | 0.300172785 m |
| Bounded-thrust second-order QP first infeasibility | 4.530 s |
| Separation at this sample | 1.672596342 m |
| Aggregate thrust margin at this sample | -2.815194884 |
| Minimum thrust-row norm at this sample | 0.492755609 |
| Fourth-order zero-disturbance minimum separation | 0.821590213 m |
| Fourth-order zero-disturbance minimum aggregate margin | 5278.600747 |
| Original disturbed GP minimum separation | 0.895125525 m |
| Original disturbed GP minimum aggregate margin | 5528.581972 |
| Original disturbed GP maximum error/(4 predictive standard deviations) | 0.335460685 |
| Eight offline GP sensitivity fits: range of maximum ratios | 0.205784–0.775492 |
| Joint conflict snapshot, aggregate margin | -136.055407 |
| Two-agent relaxation test, minimum separation at 1 ms | 0.862364652 m |
| Integral-observation GP | 37 one-second windows |

## Reproducing the independent additional tests

From the repository root, enter `december/` before following [december/README.md](december/README.md) for the execution order, expected results, numerical guard experiments, and the data dictionary. The December numerical GP uses latent posterior standard deviations, whereas the archived November implementation uses the scikit-learn predictive standard deviation including its fixed white-kernel term. The packages deliberately preserve their respective conventions.

The 16 + 13 December runs comprise 78,029 recorded team-state samples, **not** 78,029 independent trials. The 3,000-state broad test provides 9,000 edge evaluations (edges from a single team state are dependent). It yields empirical 4-sigma envelope coverage 86.97% with the 202-label training set, 65.31% with doubled disturbance amplitude, and 99.72% for broad training with 1,000 labels per edge at baseline amplitude. The 1,063 actual robust-bound violations at baseline differ from the 1,173 envelope violations. Heterogeneous 3-agent and staggered 4-/6-agent GP cases have minimum sampled separations 1.04394, 1.07194 and 0.92889 m, respectively, and no relaxation.

On 17 December 2026 all 29 December trajectories and the offline, holdout and intersample checks were regenerated from a clean copy. All 58 scientific output files (29 NPZ, 1 NPY, 23 JSON and 5 CSV) and the three regenerated PNG plots were byte-identical to their archived counterparts. See [VERIFICATION.md](VERIFICATION.md) and `verification/`. This package version updates documentation and verification evidence only; the scientific source and frozen data are unchanged. Preserve one unmodified extraction as the reference for the comparison command in the December README.

## Scope

All software is intended for numerical research. The simulations do not establish uniform GP confidence bounds, recursive feasibility, goal convergence, a general sampled-data guarantee, or flight hardware validation. Finite-step diagnostics, including small separation undershoots, blocked symmetric exchanges, and empirical uncertainty violations, are retained. The exploratory numerical guard is a supplementary diagnostic, not part of the controller of the article. No rotor allocation or motor dynamics are represented. Do not deploy the example controllers on real vehicles without independent engineering validation.

## Funding

The authors acknowledge financial support from grant PID2022-137909NB-C21 funded by MCIN/AEI/10.13039/501100011033.

## License

This archive uses two licenses for distinct components:

- **MIT** — the authors' original Python source code, including simulation, plotting, video generation and verification scripts. See [LICENSE-MIT.txt](LICENSE-MIT.txt).
- **CC BY 4.0** — the authors' original numerical data, parameter records, simulation outputs, figures, supplementary video and separately supplied documentation. See [LICENSE-CC-BY-4.0.txt](LICENSE-CC-BY-4.0.txt).

See [LICENSE.md](LICENSE.md) for the licensing scope and attribution requirements. These licenses apply to material the authors have the rights to license; third-party software dependencies and third-party material retain their respective licenses.

Please cite the version-specific GitHub release and associated article when using this material.

## Citation

Please cite both the GitHub release and the associated IEEE Control Systems Letters article.

**Software and numerical data (version 1.0.1):** Omayra Yago Nieto and Leonardo J. Colombo, *Feasibility and Singularity in High-Order Safety-Critical Control for Quadrotor UAVs*, GitHub repository, release `v1.0.1`, 2026. Available at: [https://github.com/OmayraPhD/Software_CSL_Feasibility_Singularity_HOCBF_UAVs](https://github.com/OmayraPhD/Software_CSL_Feasibility_Singularity_HOCBF_UAVs). Version-specific release: [`v1.0.1`](https://github.com/OmayraPhD/Software_CSL_Feasibility_Singularity_HOCBF_UAVs/releases/tag/v1.0.1). Citation metadata is provided in [CITATION.cff](CITATION.cff).

**Associated article:** O. Yago Nieto and L. J. Colombo, “Feasibility and Singularity in High-Order Safety-Critical Control for Quadrotor UAVs,” accepted for publication in *IEEE Control Systems Letters*, 2026. Preprint available at [arXiv:2609.19362](https://arxiv.org/abs/2609.19362). Use the journal article DOI and final bibliographic details when available.
