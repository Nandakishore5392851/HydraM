# HydraM: Split Federated Learning under Non-IID Data
**"HydraM: Mitigating Server Forgetting and Client Drift in Split Federated Learning under Non-IID Data"**
by Poorna Chandra Annaluru, Vaka Nanda Kishore Reddy, Aku Rishita and Bheemappa Halavar.

HydraM combines Hydra-style group-specific classifier heads on the server with FedAvgM on the
aggregated client-side model of sequential SplitFed. All experiments use CIFAR-10 and PyTorch.

| Folder | Paper | Experiments |
|---|---|---|
| [`1_small_cnn/`](1_small_cnn) | Table IV | Small CNN, IID: five aggregation algorithms in FL and SplitFed |
| [`2_resnet20gn_fl/`](2_resnet20gn_fl) | Table V | ResNet20-GN, IID: first FL runs, before tuning |
| [`3_iid_resnet20gn/`](3_iid_resnet20gn) | Tables VI, VII | ResNet20-GN, IID: tuned FL, SplitFed (Step and Sequential), centralized |
| [`4_noniid_hydram/`](4_noniid_hydram) | Tables VIII–XI, Algorithm 1 | ResNet20-GN, Dirichlet α = 0.1: FL, Seq, Step, HydraM, untuned runs, paired tests |

## Setup

```bash
pip install -r requirements.txt
```

Download CIFAR-10 (python version) into `data/` at the top of the repository, so that the folder
`data/cifar-10-batches-py/` exists. Folders 1 and 2 download it there automatically through
torchvision; folders 3 and 4 read it from there. To use another location, pass `--data_dir`
or set `DATA=/path/to/folder`.

## 1. Small CNN (Table IV)

100 clients, 10% per round, 100 rounds, 10 local epochs, batch size 32, client learning rate 0.05,
seed 42. The SplitFed cut is after the first conv block.

```bash
cd 1_small_cnn
bash run_fl.sh          # FL with FedAvg, FedAvgM, FedAdam, MimeLite, SCAFFOLD (uses mpirun)
bash run_splitfed.sh    # SplitFedV1 with the same five server-side rules
```

- `main.py` runs FL with MPI; the algorithm and settings are read from `config.json`.
- `src/algorithms/<name>/` holds the client and server code of each FL algorithm.
- `run_splitfed.py` and `src/splitfed/` hold the SplitFedV1 trainer and the split CNN.
- `logs/fl_runs/<algorithm>/` has the per-process logs and accuracy/loss plots of each FL run.

## 2. Initial ResNet20-GN FL (Table V)

20 clients, 75% per round, 100 rounds, 3 local epochs, batch size 64, local learning rate 0.05,
plain SGD, seed 42.

```bash
cd 2_resnet20gn_fl
bash run.sh
```

With the default server learning rate of 1.0, FedAdam and MimeLite did not train; both were run
again with server learning rates 0.01 and 0.05. Their logs contain the first attempt followed by
the rerun, and the table uses the rerun.

## 3. Tuned IID experiments (Tables VI and VII)

Same clients and rounds as folder 2, with SGD momentum 0.9, weight decay 5e-4 and a cosine
schedule. The code is in `code/`:

- `data.py`: CIFAR-10 loading, the fixed validation split and client partitions
- `fl.py`: FL training loop and the five aggregation algorithms
- `split.py`: SplitFed training with Step (`step`) and Sequential (`seq`) server updates
- `models.py`, `split_models.py`: ResNet20-GN and its split after Layer1
- `run.py`: runs one experiment and writes `runs/<name>/{config.json, log.txt, metrics.csv, summary.json}`
- `aggregate.py`: mean ± std tables over seeds from the `summary.json` files
- `centralized.py`: centralized reference training

```bash
cd 3_iid_resnet20gn
python code/tests/test_code.py      # quick CPU check
bash scripts/fl_lr_sweep.sh         # FedAvg learning-rate sweep, seed 42   -> results/fl_lr_sweep.md
bash scripts/fl_algorithms.sh       # Table VI, seeds 42-44                 -> results/fl_algorithms.md
bash scripts/splitfed.sh            # Table VII, Step and Sequential        -> results/splitfed.md
bash scripts/centralized.sh         # Table VII, centralized                -> logs/centralized.log
```

## 4. Non-IID experiments and HydraM 

Dirichlet α = 0.1 (at least 10 samples per client), otherwise the same settings as folder 3.
HydraM is in `code/split.py`: the group heads (`hydra_groups`, `hydra_head_units`) and FedAvgM on
the client-side aggregate (`_client_aggregate`). `code/parts.py` splits ResNet20-GN at the Stem,
Layer1 or Layer2 cut and forms the five client groups.

The experiments run in stages. Screening stages use seed 42 and choose by validation accuracy;
the final stages use seeds 100, 101 and 102. `code/study.py` defines every stage, and
`runs/SELECTION.json` stores the choices made after each screening stage.

| Stage | Purpose |
|---|---|
| S0 | Learning rate for FL and Sequential SplitFed (0.03, 0.05, 0.1) |
| S0b | Sequential and Step SplitFed at every cut |
| S1 | Untuned training (no momentum, weight decay or schedule) |
| S2a | Server-side methods at the Layer1 cut: FedAvgM / FedAdam on the client side, Hydra heads, CycleSL-style updates |
| S2b | The same methods at Stem and Layer2, and their combination (selected: Hydra heads + FedAvgM = HydraM) |
| S3 | Final runs: FL, Seq, Step and HydraM at Stem and Layer2 |
| S3w | Final untuned runs at Layer2 |

```bash
cd 4_noniid_hydram
bash scripts/check.sh               # environment check and CPU tests
bash scripts/run_stage.sh S0        # then S0b, S1, S2a, S2b, S3, S3w   -> results/stage_<stage>.md
bash scripts/make_tables.sh         # results/final_S3.md, results/untuned_S3w.md, results/paired.md
```

Run folders are named `<stage>_<method>_<cut>_a<alpha>_s<seed>`; in S3, `method` is HydraM, `seq`
and `step` are the two SplitFed baselines and `fl` is conventional FL. `code/pairs.txt` lists the
paired comparisons; a difference counts as significant only if all three per-seed differences have
the same sign and the two-sided paired t-test gives p < 0.05.

### Running HydraM with a different seed

Run `run.py` from `4_noniid_hydram/code` with the seed you want. The settings below are the final
HydraM settings used in the paper; change `--seed` and give the run its own `--name`:

```bash
cd 4_noniid_hydram/code
python run.py --name hydram_stem_s7 --seed 7 --mode split --server_update seq --cut stem --alpha 0.1 --lr 0.03 --server_lr_split 0.03 --rounds 100 --momentum 0.9 --wd 5e-4 --schedule cosine --client_loss_scale per_client --server_momentum_split 0.9 --hydra_groups 5 --hydra_head_units 2 --client_agg FedAvgM --server_lr 1.0 --server_momentum 0.5
```

Use `--cut layer2` for the Layer2 cut. The run is saved in `runs/hydram_stem_s7/`: the final test
accuracy is `final_test_acc` in `summary.json`, and the per-round values are in `metrics.csv`.
If CIFAR-10 is not in `data/` at the top of the repository, add `--data_dir /path/to/folder`.

The seed also sets the data partition, the initialization and the client sampling, so baselines
run with the same seed can be compared directly with HydraM:

```bash
# Sequential SplitFed
python run.py --name seq_stem_s7 --seed 7 --mode split --server_update seq --cut stem --alpha 0.1 --lr 0.03 --server_lr_split 0.03 --rounds 100 --momentum 0.9 --wd 5e-4 --schedule cosine --client_loss_scale per_client --server_momentum_split 0.9

# Conventional FL
python run.py --name fl_s7 --seed 7 --mode fl --algo FedAvg --alpha 0.1 --lr 0.1 --rounds 100 --momentum 0.9 --wd 5e-4 --schedule cosine --client_loss_scale per_client --server_momentum_split 0.9

# Table of the three runs
python aggregate.py ../runs --filter "_s7$" --by mode,cut,hydra_groups,seed
```
