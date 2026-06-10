# Millefeuille Dashboard

An interactive Streamlit dashboard for monitoring and steering Bayesian optimisation campaigns in laser direct-drive inertial confinement fusion design. Built at Imperial College London's [Centre for Inertial Fusion Studies](https://www.imperial.ac.uk/inertial-fusion-studies/) (CIFS) on top of the group's Millefeuille active-learning framework and the Chimera/Solas radiation-hydrodynamics pipeline.

The dashboard turns a running optimisation campaign, thousands of expensive simulations orchestrated on an HPC cluster, into a single browser page. It is both a visualisation tool and a control panel: you can inspect any run, retrain and cross-validate surrogates on a GPU node, and submit new simulation jobs without leaving the UI.

<!-- Add a screenshot here once the repo is public -->
<!-- ![Dashboard overview](docs/screenshot_overview.png) -->

## Features

| Tab | What it does |
|---|---|
| **Overview** | Campaign timeline, top 15 performers, latest 15 runs, and live job status pulled from `qstat` |
| **IFAR vs Adiabat** | Plots every design on the stability plane against the Goncharov boundary, showing which designs survive realistic 2D physics |
| **Parameter Sensitivity** | Correlation heatmap, corner plot, and single-parameter scatter views across the 8 to 10 dimensional design space |
| **Lagrangian Streaks** | Renders Lagrangian shock plots for individual runs and can configure, submit, and track 2D Chimera streak jobs via PBS |
| **Parameter Space** | Surrogate-predicted optimal performance as each input is swept, maximised over all other inputs, executed as a notebook on a GPU node |
| **Surrogate Analysis** | Trains a single-fidelity GP surrogate on all campaign data and evaluates it with k-fold cross-validation on a GPU node |
| **Run Browser** | Filterable table of every simulation with a per-run detail view and side-by-side comparison of any two runs |

Additional behaviour worth knowing about:

- **Live campaign tracking.** The sidebar polls PBS for active campaign jobs and shows progress against the driver's target run count, with start/stop controls.
- **GPU-aware notebook execution.** Surrogate training and parameter-space sweeps are real notebooks executed on compute nodes via `jupyter nbconvert` and `qsub`, with logs and output figures streamed back into the dashboard.
- **State-file versioning.** Campaigns checkpoint their state to CSV at every batch; the sidebar lets you load any historical state and replay the campaign at that point in time.

## Requirements

- Python 3.10+ with `streamlit`, `pandas`, `numpy`, `plotly`, and `torch` (CUDA build recommended for the surrogate tabs)
- The Millefeuille framework importable from the repository root
- A PBS-based cluster for job submission features (developed on Imperial's CX3); the visualisation tabs work fine on a laptop with local state files

## Running it

The launcher handles the conda environment, a GPU pre-flight check, and a `libcuda.so.1` path fix that conda activation tends to break on HPC:

```bash
./launch_dashboard.sh          # default port 8501
./launch_dashboard.sh 8502     # custom port
```

Or run Streamlit directly:

```bash
streamlit run mf_dashboard.py --server.port 8501
```

### On HPC

Login nodes have no GPU, so the launcher warns you and prints the command to request an interactive GPU job. Once running on a compute node, port-forward from your local machine:

```bash
ssh -L 8501:<compute-node>:8501 <username>@login.hpc.ic.ac.uk
```

Then open `http://localhost:8501` in your browser.

## Expected directory layout

The dashboard discovers campaign data relative to its own location:

```
.
├── mf_dashboard.py
├── launch_dashboard.sh
├── states/                  # campaign state CSVs (one per checkpoint)
├── domains/                 # parameter-domain JSON configs
├── trained_surrogates/      # saved GP surrogates
├── single_run_outputs/      # per-run simulation outputs
└── logos/
```

Campaign data is not included in this repository.

## Background

The optimisation campaigns this dashboard serves are described in my MSci thesis, *Optimising Direct Drive Inertial Fusion via Multi-fidelity Active Learning* (Imperial College London, 2026): three campaigns totalling roughly 14,000 1D and 10 2D Chimera simulations over an 8 to 10 dimensional target design space, using a stability-penalised objective to find implosion designs that survive realistic 2D physics.

## Acknowledgements

Built on the Millefeuille active-learning framework of Crilly et al. and the Chimera/Solas radiation-hydrodynamics codes developed at Imperial College London. Developed with the support of Prof. Jeremy Chittenden, Dr. Aidan Crilly, and Dr. Philip Moloney at the Centre for Inertial Fusion Studies.
