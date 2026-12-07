# Adaptive energy-system planning under spatial weather uncertainty

This repository provides the research implementation of a graph neural network conditional generative adversarial network (GNN-cGAN), a multistage adaptive certainty-equivalent (SCEQ) planning policy, and a multicut Benders decomposition solver. The reference case is Lvliang, China. The same modelling framework applies across the five study regions by substituting region-specific inputs for candidate sites, resources, demand, technologies, infrastructure and constraints. The packaged input adapter follows the Lvliang schema and its site ordering.

## Reproduce the reference case

Use Python 3.10 with a working Gurobi 11 licence that permits models of the reference case's size. Configure the licence through your Gurobi installation. The planning example runs on CPU. The weather modules support PyTorch on CPU or CUDA and use PyTorch Geometric. The dependency ranges follow versions exercised during packaging.

```sh
python -m venv .venv
```

Activate `.venv` (PowerShell: `.\.venv\Scripts\Activate.ps1`; Bash: `source .venv/bin/activate`) and run:

```sh
python -m pip install -r requirements.txt
python run_demo.py
```

The demo solves a single realised weather path over four five-year stages (2030, 2035, 2040 and 2045, ending in 2050). At each stage it uses realised inputs through the current year and the archived certainty-equivalent profiles for the subsequent stages. It commits the current stage's builds and uses them as predetermined capacity in subsequent solves. The operational representation uses 12 monthly representative days per stage. The Benders master receives cuts from the associated operational subproblems and uses a relative bound-gap tolerance of 0.5%.

A successful run writes `demo_output/summary.json`, with one record per stage, new wind, solar and storage MW, project-level new builds, objective bounds, relative gap, iteration and cut counts, and elapsed time. The stage upper bounds describe successive rolling problems with overlapping horizons. Capacity values are new commitments in each stage. Solver versions and hardware may affect the iteration trace, runtime and individual project allocations.

## Repository layout

| Path | Contents |
| --- | --- |
| `run_demo.py` | Four-stage reference entry point |
| `src/sceq_lib/` | Rolling planning, input adaptation, weather generation and metrics |
| `src/benders_fixed_v6/` | V7 multicut Benders solver and CSV input reader, under the source package name |
| `example_data/static/` | Generator, cost, grid connection, time structure and constraint tables |
| `example_data/path_000/` | Four annual operational input files for one realised weather path |
| `example_data/ce/` | Archived certainty-equivalent input profiles |
| `example_data/sites.csv` | Lvliang weather graph nodes and static features |

## Weather generation and siting analysis

The planning demo starts from archived weather-derived inputs. The training modules `src/sceq_lib/train_normal.py` and `src/sceq_lib/train_extreme.py` accept `--data-dir`, `--sites` and `--output`. Training uses daily arrays with 24 hours, 222 ordered graph nodes and four weather channels. Normal samples reside in `Normal/`. The extreme trainer expects separate heatwave, coldwave and heavy precipitation directories.

```sh
python -m src.sceq_lib.train_normal --help
python -m src.sceq_lib.train_extreme --help
python -m src.sceq_lib.weather_generation --help
```

To generate new paths, supply the two fitted generator checkpoints, the normal-day arrays used to fit the weather scaler and initialise the first day, and the load-prediction model and its preprocessing artifacts. The expected filenames and default asset layout are defined in `src/sceq_lib/config.py`. Use model artifacts from a trusted source. To prepare regional planning inputs from generated paths, align site and project order, apply the regional demand calibration, construct the expected future-stage profiles, and provide the static tables consumed by the solver. The Lvliang runner uses a single demand series in the `inside_lvliang` zone. Regional input adapters can map zonal demand to the same solver table schema.

Summarise wind or solar siting through any planning stage using the project-level commitments from completed paths:

```sh
python -m src.sceq_lib.metrics --technology wind demo_output/summary.json
```

The metrics include site build frequency, pairwise Jaccard overlap, pairwise total variation distance between spatial capacity shares, concentration (HHI), and capacity-weighted site variation. Frequencies and Jaccard use cumulative commitments strictly greater than 0.1 MW by default. A pair with two empty site sets is excluded from Jaccard. Spatial distances use pairs with positive capacity on both paths. Pairwise statistics require at least two eligible paths. Storage is modelled at regional or load-zone scale in this case.

## Data and licence

The realised inputs derive from Lvliang archive path 000. Each annual NPZ contains `wind_cf` and `solar_cf` (8,760 hourly values by 222 sites) and `load` (8,760 hourly MW). Arrays retain their archived values and precision. Source weather years 2025, 2030, 2035 and 2040 map in order to planning stages 2030, 2035, 2040 and 2045. The demand series include the archived growth-scenario scaling. The three CE arrays contain the corresponding planning inputs at 288 timepoints per stage. The full ensemble, raw meteorological series, training arrays, fitted checkpoints and Gurobi licence are omitted from the example.

The code is provided under the MIT License. Example data retain the rights and terms of their underlying sources. The repository grants no separate licence for third-party data or solver software.
