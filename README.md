# TopoPrune: Robust Data Pruning via Unified Latent Space Topology

<p align="center">
  <img src="visuals/topoprune.svg" alt="TopoPrune" width="900"/>
  <p align="center">
    This repository contains code from <i><b>TopoPrune</b></i>. The paper can be accessed on <a href="https://openreview.net/forum?id=DulZFWkYOG&filter=excludedInvitations%3ANeurIPS.cc%2F2026%2FConference%2FSubmission11865%2FReviewer_.%2A%2F-%2FLLM_Interaction&nesting=2&sort=date-desc"> <strong>OpenReview »</strong></a> or <a href="https://arxiv.org/abs/2602.02739"><strong>Arxiv »</strong></a>. Or view the <a href="https://arjunroy.dev/projects/topoprune/"><strong>Project Page »</strong></a>
</p>

## Summary
**TopoPrune** is a dataset pruning framework that overcomes the instability of traditional geometric methods by using a dual-scale topological analysis. By combining a _global manifold projection_ with a local importance score derived from _differentiable persistent homology_, it creates coresets that are robust to noisy features and have superior architecture transferability.


## Installation
After cloning the repository, install environmental dependencies, we use Conda below (Anaconda, Miniconda, Mamba etc.), but any package manager should suffice as long as `python>=3.11` is enforced.
```bash
conda create -n topoprune python=3.11

# activate and install dependencies
conda activate topoprune
pip install -r requirements.txt
```

Certain external libraries are needed in order to use the `multipers` library. These are explained in the `multipers` [documentation](https://davidlapous.github.io/multipers/compilation.html), but we summarize what is needed below.
```bash
# more dependencies are needed
conda install llvm-openmp cgal cgal-cpp gmp mpfr eigen cmake -c conda-forge

# mpfree
git clone https://bitbucket.org/mkerber/mpfree/
cd mpfree
cmake .
make
cp mpfree $CONDA_PREFIX/bin/
cd ..

# function_delaunay
git clone https://bitbucket.org/mkerber/function_delaunay/
cd function_delaunay
sed -i "8i find_package(Eigen3 3.3 REQUIRED NO_MODULE)\nlink_libraries(Eigen3::Eigen)\n" CMakeLists.txt
cmake .
make
cp main $CONDA_PREFIX/bin/function_delaunay
cd ..
```

`multipers` looks up `mpfree` and `function_delaunay` on your `PATH` (so activate the environment before running), and
its kernel density estimates use KeOps, which needs the CUDA libraries at runtime:
```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64
export LIBRARY_PATH=$LIBRARY_PATH:/usr/local/cuda/lib64
```


## Datasets
This study includes analyses on three datasets (`cifar10`, `cifar100`, and `ImageNet`). `cifar10` and `cifar100` are installed via `torchvision` within the training and evaluation scripts. To download `ImageNet` run `install_datasets.sh` as follows
```bash
bash install_datasets.sh --help
Usage: install_datasets.sh -a parameterA -b parameterB -c parameterC -d parameterD
        -a Download and install ImageNette?     type:(Y/N)
        -b Download and install mini-ImageNet?  type:(Y/N)
        -c Download and install ImageNet?       type:(Y/N)
        -d Directory path for datasets          type:PATH

# Example for downloading only ImageNet
bash install_datasets.sh -a N -b N -c Y -d /path/to/download/dataset
```


## Run Experiments
Both topological scoring (`run_selection_multipers.sh`) and coreset selection and training (`run_main.sh`) scripts have
user arguments at the top. Update them with your paths, model and hyperparameters. You can run these scripts in the
background with `nohup` or `tmux`.

### 1. Topological dataset scoring
`selection_multipers.py` embeds the training set with an ImageNet-pretrained proxy network, projects it with UMAP and
computes the per-sample **density** and **persistence** scores. Scores are saved to `index/ph_scores/<dataset>/`.
```bash
nohup bash run_selection_multipers.sh > /path/to/log/output &

# or directly, e.g. with a different proxy network or a perturbed embedding (Sec. 4.3)
python selection_multipers.py --dataset CIFAR100 --data ~/datasets/cifar100 --arch vit_l_16 --steps 6 --workers 16
python selection_multipers.py --dataset CIFAR100 --data ~/datasets/cifar100 --latent-noise 4
python selection_multipers.py --dataset CIFAR100 --data ~/datasets/cifar100 --corruption frost --severity 3
```

### 2. Coreset selection and training
```bash
nohup bash run_main.sh > /path/to/log/output &

# e.g. TopoPrune at 90% pruning on CIFAR-100 with the precomputed ResNet-50 scores
python main.py --dataset CIFAR100 --data_path ~/datasets/cifar100 --model ResNet18 --selection TopoPrune \
    --fraction 0.1 --balance False --num_exp 3 --epochs 200 --batch 128 -se 0 --lr 0.1 \
    --topo_scores index/ph_scores/cifar100/resnet50_weak_delaunay_loss_normalized_51steps_2dim.pkl
```
All TopoPrune options are command-line arguments of `main.py` (see `python main.py --help`):

| Argument | Default | Description |
|---|---|---|
| `--topo_scores` | `None` | Precomputed scores from `selection_multipers.py`; computed on the fly if omitted |
| `--proxy_arch` | `resnet50` | torchvision proxy network for embeddings (also used by `D2` and `ModerateDS`) |
| `--features_path` | `None` | Cached embeddings (`.npz` with `features`, `targets`) used instead of `--proxy_arch` |
| `--topo_steps` / `--topo_complex` / `--topo_bandwidth` | `6` / `weak_delaunay` / `0.4` | Persistence optimization settings for on-the-fly scoring |
| `--topo_alpha` / `--topo_beta` | `0.5` / `0.5` | Weights of the local persistence and global density scores (Eq. 5) |
| `--topo_jobs` | `8` | Parallel worker processes for on-the-fly persistence optimization (one class per job, see [Runtime](#runtime-and-parallelization)) |
| `--mislabel_ratio` | paper default | Fraction of data filtered as mislabeled (table below) |
| `--mislabel_score_path` | `index/td_mislabel_data_score/<dataset>/...` | Training-dynamics (AUM) scores used for mislabel filtering |
| `--mislabel_proxy` | `aum` | `aum`, `nlps` (kNN label impurity) or `none` |

The mislabel ratio is shared by `TopoPrune`, `CCS` and `D2`. If `--mislabel_ratio` is not given, it is set from the
dataset and pruning rate (paper Table 20b):

| Pruning Rate | CIFAR-10 | CIFAR-100 | ImageNet-1K |
|:------------:|:--------:|:---------:|:-----------:|
|     30%      |    0%    |    10%    |     0%      |
|     50%      |    0%    |    20%    |     10%     |
|     70%      |   10%    |    20%    |     20%     |
|     80%      |   10%    |    40%    |     20%     |
|     90%      |   30%    |    50%    |     30%     |

`D2` also uses its per-dataset, per-rate neighbourhood size and γ from the paper's baseline runs (`D2_PRESETS` in
`deepcore/methods/d2.py`), unless you override them.

### Precomputed scores and data layout
The score files used in the paper are included, so `main.py` can be run without `selection_multipers.py` (see `index/info.md`):

| Path | Content |
|---|---|
| `index/ph_scores/{cifar10,cifar100,ImageNet}/` | ResNet-50 topological scores (main results), used with `main.py --topo_scores` |
| `index/ph_scores/cifar100/architectures/` | Scores for 10 proxy networks (ResNet → ViT, OpenCLIP) and their distances to the class prototype (Sec. 4.4) |
| `index/ph_scores/cifar100/noise/` | Scores under latent noise, input noise and CIFAR-C corruptions (Sec. 4.3) |
| `index/td_mislabel_data_score/` | Training-dynamics scores for mislabel filtering |
| `results/paper/` | Paper accuracies (Tables 8, 16–19) as CSV, and in `coresets/` the exact coresets used to train the input-noise and corruption entries of Tables 17–18 |
| `results/reference_run/` | Independent re-run of this repository's pipeline from scratch for the CIFAR-100 architecture and noise experiments (same file names as `index/ph_scores/cifar100/`), used by the notebooks |
| `cache/` | Local, not tracked: embeddings and anything you recompute |


## Runtime and Parallelization
The persistence optimization of each class is independent, so classes are processed in parallel worker processes
(`selection_multipers.py --workers`, `main.py --topo_jobs`; default 8, one thread each). Scores are identical for any
number of workers, so use as many as you have free cores.

End-to-end scoring time on CIFAR-100 (ResNet-50 embeddings, 6 steps, AMD EPYC 7502), including UMAP (59 s) and
selection:

| Complex | 1 worker | 8 workers | 16 workers |
|:---|---:|---:|---:|
| weak-Delaunay (default) | 772 s | 165 s | 128 s |
| Vietoris–Rips | 1,625 s | 271 s | 184 s |

See Appendix B.2 (Table 7) of the paper for the comparison with D2 and Moderate-DS. To rerun the benchmark:
`python notebooks/benchmark_runtime.py --workers 1 8 16` (add `--complex rips` for Vietoris–Rips).

UMAP runs single-threaded because its seed is fixed for reproducibility; without a seed it takes about 10 s. Our results
use umap-learn 0.5.7. Version 0.6.0 is faster without a seed but not with one, and produces a different layout for the
same seed, so pin `umap-learn==0.5.7` to reproduce `results/reference_run/` exactly.


## Reproducing the Paper Analyses
The `notebooks/` directory reproduces the architecture and robustness analyses on CIFAR-100. Each notebook compares
scores recomputed from scratch with the scores used in the paper, and reports the paper's training accuracies next to
them.

| Notebook | Paper results |
|---|---|
| [`notebooks/architecture_ablation.ipynb`](notebooks/architecture_ablation.ipynb) | Table 8 (density/persistence correlation), Fig. 3 (metric stability across architectures), Figs. 11–13 (UMAP of one class coloured by density / persistence / unified score for ResNet-18 → ViT-L-16), Table 19 and Fig. 5 (transfer from 10 proxies to a ResNet-18 target) |
| [`notebooks/noise_robustness.ipynb`](notebooks/noise_robustness.ipynb) | Sec. 4.3: Table 3 and Tables 16–18 (isotropic latent noise, input noise, CIFAR-C corruptions), and coreset reproduction against the exact paper coresets |

Set `DATA_PATH` (and optionally `LABEL`, the CIFAR-100 class to visualize, 14 = butterfly by default) in the first cell
and run all cells from the `notebooks/` directory. `SCORES` selects the re-run that the paper scores are compared with:

| `SCORES` | Re-run scores | Cost |
|---|---|---|
| `'reference'` (default) | shipped in `results/reference_run/` | Architectures: about a minute, no GPU. Noise: ≈ 20 min of GPU time the first time, to extract the perturbed ResNet-50 embeddings that D2 and Moderate-DS select from |
| `'scratch'` | recomputed by you (features → UMAP → persistence optimization), cached in `cache/` | about 1 h (architectures) or 1.5 h (noise) on one GPU + 16 CPU cores |
| `'paper'` | none, only the paper's score files (reproduction checks are skipped) | seconds, no GPU |

To fill the `'scratch'` cache in parallel first:
```bash
python notebooks/reproduce.py --data_path ~/datasets/cifar100 architectures --gpus 0 1 2 3
python notebooks/reproduce.py --data_path ~/datasets/cifar100 noise --gpus 0 1 2 3
```
Both notebooks end with the `main.py` commands to retrain any table entry.
