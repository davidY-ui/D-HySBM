# D-HySBM: Hypergraph Message Passing

Belief propagation (BP), expectation-maximization (EM), and sampling for order-resolved hypergraph stochastic block models (HSBM) and degree-corrected models (DCHSBM).

**Code and extensions** by Dawei Ye

**Companion manuscript** *Statistical physics of Information Propagation in Hypergraph Block Models*, Dawei Ye and Pan Zhang.

## Origin of the architecture and required acknowledgment

D-HySBM extends the [message-passing framework and implementation](https://github.com/nickruggeri/hypergraph-message-passing) of Nicolò Ruggeri, Alessandro Lonardi, and Caterina De Bacco. Please cite their [2024 paper](https://doi.org/10.1088/1742-5468/ad343b) when using this framework.

## Installation

Use Python 3.10 in a virtual environment. Run commands from the repository root.

```sh
python -m pip install -r requirements-plotting.txt joblib jupyterlab
```

Plotting, sampling, and CPU population dynamics use Python. For BP and EM fits, install Rust with edition 2024 support and build [rust_hysbm](rust_hysbm/) in the same environment.

```sh
python -m pip install "maturin>=1.15,<2"
maturin develop --release --manifest-path rust_hysbm/Cargo.toml
```

## Reproducing the notebook figures

Run `python -m jupyter lab` from the repository root. For Table IV, run the first notebook below with its default settings. The [two school summaries](data/processed_input_1/Table_IV_merged_20261229/) contain all inputs for the default figures.

| Notebook | Results and inputs |
| --- | --- |
| [realdata_plot_Table_IV.ipynb](realdata_plot_Table_IV.ipynb) | Per-order and common-test AUC, student NMI, class averages, and convergence. |
| [realdata_sensitivity.ipynb](realdata_sensitivity.ipynb) | Sections 2 and 4 use the summaries. Sections 1, 3, and 5 need local fits in `validation/r2_school/results/`. |
| [main_plot.ipynb](main_plot.ipynb) | Order mixtures, runtime, fixed incidence, and signal compensation from [saved results](plot_data/main_plot/). |
| [main_plot_DCHSBM.ipynb](main_plot_DCHSBM.ipynb) | Degree correction and activity heterogeneity from [saved results](plot_data/dchsbm/). |
| [transition_detectivity.ipynb](transition_detectivity.ipynb) | Analytical transition curves. |
| [BP_growth_validation_multigeneration.ipynb](BP_growth_validation_multigeneration.ipynb) | Single- and multigeneration BP growth from [cached measurements](plot_data/bp_growth/). |
| [main_KS_threshold.ipynb](main_KS_threshold.ipynb) | Part I simulates perturbations near `G=1`. Part II requires a population dynamics summary or a new calculation. |
| [temporal_theory_phase_transition.ipynb](temporal_theory_phase_transition.ipynb) | The theory cells run independently. Empirical figures require local temporal and static simulation archives. |
| [realdata_plot.ipynb](realdata_plot.ipynb) | Earlier [High School fits](plot_data/realdata/). Set the paths below. |

In the first code cell of `realdata_plot.ipynb`, edit the matching lines before `DATASET_PROFILES`.

```python
DATASET_NAME = "high_school"
PROJECT_DIR = Path.cwd()
PROCESSED_INPUT = PROJECT_DIR / "plot_data" / "realdata"
```

## Message passing with fixed parameters

The [tiny graph](examples/tiny/) has eight nodes and two communities. `--n` fixes community proportions. Pair `--p` with `--fix_hye_size` to fix affinities.

```sh
python main_message_passing_loop.py --hye_file examples/tiny/edges.txt --N 8 --K 2 --n examples/tiny/n_vals.txt --p examples/tiny/p_vals.json --fix_hye_size examples/tiny/orders.txt --em_iter 1 --mp_iter 100 --mp_patience 5 --dropout 0 --dropout_vertex 0 --dropout_FVS 0 --n_jobs 1 --seed 123 --save_dir outputs/tiny
```

## Expectation-maximization inference

Omit the fixed parameters to learn memberships, proportions, and affinities.

```sh
python main_message_passing_loop.py --hye_file examples/tiny/edges.txt --N 8 --K 2 --model hsbm --affinity-update paper-w --em_iter 5 --mp_iter 100 --mp_patience 5 --dropout_FVS 0 --n_jobs 1 --seed 123 --save_dir outputs/tiny_em
```

`paper-w` learns normalized affinities with order-specific scales. For grouped fitting, pass `--shared_hye_sizes` a JSON file containing, for example, `[[2,3],[4,5]]`. `inferred_params.npz` records the fitted parameters and convergence diagnostics. Short runs may reach the iteration limit.

## Sampling synthetic data

```sh
python main_sampling_dc.py --model hsbm --p examples/tiny/p_vals.json --selected_hye_sizes examples/tiny/orders.txt --node_assignments examples/tiny/node_assignments.txt --allow_repeated False --seed 123 --save_dir outputs/tiny_sampling
```

Sampling saves `results.pkl` and `args.pkl`. For DCHSBM, use `--model dchsbm --theta PATH` with one activity vector per order.

## Input formats

Node and community IDs start at zero. Text edge lists contain one space-separated hyperedge per line. Use `--N` to retain isolated nodes. Order files contain one integer per line. Affinity JSON files map each order to a symmetric `K × K` matrix of pair probabilities.

## Other drivers and results

### Synthetic experiments

These examples compare observation budgets, run a small population dynamics calculation, and measure cross-order covariance.

```sh
python D_function_m2_revision.py --output-dir outputs/budget
python D_function_m2_population_dynamics.py --backend cpu
python D_function_m2_cross_order.py --smoke --output outputs/cross_order
```

For Part II of `main_KS_threshold.ipynb`, set `MODE="load"` and point `LOAD_FILE` to the printed summary NPZ. The CPU example checks one case at low resolution. Add `--full` for the 12-case grid. The CUDA backend requires `nvcc` and a compatible GPU.

The [fixed-budget](D_function_m2_collapse_multiseed.py) and [signal compensation](D_function_m2_signal_multiseed.py) scripts start batches even with `--help`. Check their `__main__` settings first. The [legacy layer-addition driver](D_function_m5_sharec_multiseed.py) requires `sampling_multiseed_dc`, which is absent from this branch.

### School experiments

[Table IV](D_realdata_Table_IV_multiseed.py) compares shared and order-specific `W` on the same five folds across eight order sets. Both models retain order-specific scales and the [finite-size correction](src/model/update_w_finite_size.py).

| Dataset | Communities | Initialization seeds |
| --- | ---: | --- |
| High School | 9 | 237–336 |
| Primary School | 10 | 237–336 |

The driver selects jointly converged pairs in seed order. The notebook uses the first two per fold by default. Set `COHORT="paired"` to require ten per fold or `"all_joint"` to use all qualifying pairs.

Individual-fit plots require the full archives. Retraining requires the original graphs, protocols, and five folds under `data/processed_input_1/`. Related scripts cover [model comparisons](D_realdata_W_compare.py), [layer scales](D_realdata_W_scale.py), and [order grouping](realdata_group_search.py).

### Degree-corrected and temporal models

Use [sampling_multiseed_dchsbm.py](sampling_multiseed_dchsbm.py) and [DC_m2_multiseed.py](DC_m2_multiseed.py) for degree-corrected experiments. The temporal notebook uses [activity distributions](src/model/sampling_dc_time.py) and [threshold calculations](sampling_time_multiseed.py). The full temporal fitting pipeline is outside this branch.

## Data and repository layout

```text
src/                      Models, sampling, numerical routines, and data loaders
rust_hysbm/               Native BP updates
examples/tiny/            BP, EM, and sampling inputs
plot_data/                Earlier plotting inputs and saved fits
data/processed_input_1/   Two compact Table IV summaries
tools/                    Notebook verification and data preparation
```

## Citation and licensing

See [CITATION.cff](CITATION.cff) for software attribution. Cite the manuscript separately where relevant. The [MIT license](LICENSES/hypergraph-message-passing-MIT.txt) covers the upstream material identified in [third-party notices](THIRD_PARTY_NOTICES.md).
