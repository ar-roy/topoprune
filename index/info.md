- `ph_scores/<dataset>/` contains precomputed TopoPrune scores (persistence + density + UMAP embedding) from `selection_multipers.py`.
  - `ph_scores/cifar100/architectures/`: scores for 10 proxy networks (Sec. 4.4 / Appendix C.1) and `prototype_distances.npz`
    (Euclidean distance to the class-median prototype in each network's embedding space, Fig. 3a).
  - `ph_scores/cifar100/noise/`: ResNet-50 scores under latent noise (`latent{k}`), input noise (`input{k}`) and CIFAR-C
    corruptions at severity 3 (`{corruption}3`) (Sec. 4.3).
- `td_mislabel_data_score` contains precomputed mislabel scores (AUM, forgetting) captured over training.

An independent re-run of the CIFAR-100 architecture and noise scores with this repository's code is in
`results/reference_run/ph_scores/cifar100/` (same file names); the notebooks in `notebooks/` compare the two.

These can be used directly by the coreset generation (`main.py --topo_scores <file>`) without running `selection_multipers.py` beforehand.
Score files are pickled dictionaries with keys `persistence` (older files: `entropy`), `density`, `targets` and `features2d`;
load them with `deepcore.methods.methods_utils.topological.load_topological_scores`.
