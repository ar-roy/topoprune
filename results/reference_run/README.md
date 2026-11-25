# Reference re-run (CIFAR-100)

Topological scores for the architecture (Sec. 4.4) and robustness (Sec. 4.3) experiments, recomputed from scratch with
this repository's code. The file names match `index/ph_scores/cifar100/`, which holds the score files used for the
paper. The notebooks in `notebooks/` load these files by default (`SCORES = 'reference'`), so they don't have to rerun
the persistence optimization.

Pipeline: ImageNet-1K torchvision features → UMAP (15 neighbours, `min_dist = 0.1`, cosine, seed 42) → per-class KDE
density (bandwidth 0.4) and persistence optimization (weak-Delaunay complex, H1; 51 steps for the architecture and
latent-noise runs, 6 for input noise and corruptions), as implemented in `notebooks/reproduce.py` and
`deepcore/methods/methods_utils/topological.py`.

| File | Keys |
|---|---|
| `ph_scores/cifar100/architectures/*.pkl`, `ph_scores/cifar100/noise/*.pkl` | `persistence`, `density`, `targets`, `features2d` (UMAP coordinates) |
| `ph_scores/cifar100/architectures/prototype_distances.npz` | Distance to the class-median prototype per architecture (Fig. 3a) |

Environment: Python 3.11.9, torch 2.5.1, torchvision 0.20.1, umap-learn 0.5.7, multipers 2.3.1, numpy 2.1.0,
scikit-learn 1.6.0, NVIDIA A40.

UMAP is not bit-reproducible across library versions and hardware, so these files differ from the paper's. Density and
the score distributions agree closely, but per-sample persistence ranks do not. `notebooks/architecture_ablation.ipynb`
(§5) and `notebooks/noise_robustness.ipynb` (§4) quantify the agreement.
