import numpy as np
import torch

from .earlytrain import EarlyTrain
from .methods_utils.topological import (
    load_features,
    run_umap,
    compute_topological_scores,
    load_topological_scores,
    class_density,
    default_mislabel_ratio,
    default_mislabel_score_path,
    mislabel_keep_index,
    select_topoprune,
)
from ..nets.nets_utils import MyDataParallel


class TopoPrune(EarlyTrain):
    """
    TopoPrune: robust data pruning via unified latent space topology.

    Scores every training sample with (i) a global density score on a UMAP manifold projection and (ii) a local
    persistence score from differentiable multi-parameter persistent homology, then selects a coreset by stratified
    sampling on the unified score `alpha * persistence + beta * (1 - density)` after mislabel filtering.

    All options are exposed through `main.py` (see the "TopoPrune" and "Mislabel filtering" argument groups).

    Args:
        scores_path (str): precomputed scores from `selection_multipers.py` (e.g. `index/ph_scores/cifar100/...pkl`).
            If None, the scores are computed on the fly (feature extraction + UMAP + persistence optimization).
        proxy_arch (str): torchvision network used for embeddings when computing scores on the fly.
        features_path (str): optional cached embeddings (`.npz` with `features`, `targets`) instead of `proxy_arch`.
        dim_reduction, umap_neighbors, umap_min_dist: UMAP projection hyperparameters.
        tda_steps (int): persistence optimization steps.
        tda_complex (str): multipers complex ('weak_delaunay' or 'rips').
        kde_bandwidth (float): bandwidth of the density bifiltration and of the density score.
        alpha (float): weight of the local persistence score.
        beta (float): weight of the global density score.
        persistence_importance (str): 'high' (high persistence is important) or 'low'.
        stratified_sampling (str): 'binned' (default), 'base' or 'none'.
        intra_stratified_random (bool): sample uniformly within strata (True) or by persistence (False).
        mislabel_proxy (str): 'aum' (training-dynamics scores), 'nlps' (kNN label impurity) or 'none'.
        mislabel_ratio (float): fraction of training data filtered as mislabeled. None -> paper default (Table 20b).
        mislabel_score_path (str): training-dynamics scores for `mislabel_proxy='aum'`. None -> `index/` default.
        n_jobs (int): parallel workers for the per-class persistence optimization.
    """

    def __init__(self, dst_train, args, fraction=0.5, random_seed=None, epochs=200, specific_model=None,
                 balance: bool = False,
                 scores_path: str = None,
                 proxy_arch: str = 'resnet50',
                 features_path: str = None,
                 dim_reduction: int = 2,
                 umap_neighbors: int = 15,
                 umap_min_dist: float = 0.1,
                 tda_steps: int = 6,
                 tda_complex: str = 'weak_delaunay',
                 kde_bandwidth: float = 0.4,
                 alpha: float = 0.5,
                 beta: float = 0.5,
                 persistence_importance: str = 'high',
                 stratified_sampling: str = 'binned',
                 intra_stratified_random: bool = True,
                 mislabel_proxy: str = 'aum',
                 mislabel_ratio: float = None,
                 mislabel_score_path: str = None,
                 n_jobs: int = 1,
                 **kwargs):
        super().__init__(dst_train, args, fraction, random_seed, epochs, specific_model, **kwargs)
        self.balance = balance
        self.n_train = len(dst_train)
        self.scores_path = scores_path
        self.proxy_arch = proxy_arch
        self.features_path = features_path
        self.dim_reduction = dim_reduction
        self.umap_neighbors = umap_neighbors
        self.umap_min_dist = umap_min_dist
        self.tda_steps = tda_steps
        self.tda_complex = tda_complex
        self.kde_bandwidth = kde_bandwidth
        self.alpha = alpha
        self.beta = beta
        self.persistence_importance = persistence_importance
        self.stratified_sampling = stratified_sampling
        self.intra_stratified_random = intra_stratified_random
        self.mislabel_proxy = mislabel_proxy
        self.mislabel_ratio = default_mislabel_ratio(args.dataset, fraction) if mislabel_ratio is None \
            else mislabel_ratio
        self.mislabel_score_path = mislabel_score_path or default_mislabel_score_path(args.dataset)
        self.n_jobs = n_jobs
        self._features = None

    # EarlyTrain hooks: TopoPrune is training-free.
    def before_train(self):
        pass

    def after_loss(self, outputs, loss, targets, batch_inds, epoch):
        pass

    def before_epoch(self):
        pass

    def after_epoch(self):
        pass

    def while_update(self, outputs, loss, targets, epoch, batch_idx, batch_size):
        pass

    def before_run(self):
        if isinstance(self.model, MyDataParallel):
            self.model = self.model.module

    def num_classes_mismatch(self):
        raise ValueError("num_classes of pretrain dataset does not match that of the training dataset.")

    def features(self):
        if self._features is None:
            self._features = load_features(self.args, self.proxy_arch, self.features_path)
        return self._features

    def compute_scores(self):
        """Topological scores for the training set (loaded from `scores_path` when given)."""
        if self.scores_path is not None:
            scores = load_topological_scores(self.scores_path)
            scores['density'] = class_density(scores['features2d'], scores['targets'], self.kde_bandwidth)
            return scores
        features, targets = self.features()
        features_2d = run_umap(features, self.dim_reduction, self.umap_neighbors, self.umap_min_dist)
        return compute_topological_scores(features_2d, targets, steps=self.tda_steps, bandwidth=self.kde_bandwidth,
                                          complex=self.tda_complex, n_jobs=self.n_jobs)

    def finish_run(self):
        scores = self.compute_scores()
        if len(scores['persistence']) != self.n_train:
            raise ValueError(f'Score file has {len(scores["persistence"])} samples, training set has {self.n_train}.')

        features, targets = self.features() if self.mislabel_proxy == 'nlps' else (None, None)
        keep_index = mislabel_keep_index(self.n_train, self.mislabel_ratio, proxy=self.mislabel_proxy,
                                         score_path=self.mislabel_score_path, features=features, targets=targets)
        print(f'TopoPrune: fraction={self.fraction}, mislabel ratio={self.mislabel_ratio} ({self.mislabel_proxy}), '
              f'alpha={self.alpha}, beta={self.beta}')
        indices = select_topoprune(
            scores['persistence'], scores['density'], self.fraction, keep_index=keep_index,
            alpha=self.alpha, beta=self.beta, persistence_importance=self.persistence_importance,
            stratified=self.stratified_sampling, intra_stratified_random=self.intra_stratified_random,
        )
        return {"indices": np.asarray(indices)}

    def select(self, **kwargs):
        # Training-free: skip EarlyTrain's proxy-model construction and training loop.
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        return self.finish_run()
