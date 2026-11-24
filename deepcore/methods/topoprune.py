import torch
import numpy as np
import multipers.torch.rips_density as mpt
from tqdm import tqdm
import time
import pickle
from sklearn.neighbors import NearestNeighbors
from annoy import AnnoyIndex

from .earlytrain import EarlyTrain
from .methods_utils import (
    loss_normalized,
    custom_map,
    run_umap,
    get_features_torchvision,
    get_idx_persistence_density,
    mislabel_mask,
    mislabel_mask_knn,
)
from ..nets.nets_utils import MyDataParallel


class TopoPrune(EarlyTrain):
    def __init__(
        self,
        dst_train,
        args,
        fraction=0.5,
        random_seed=None,
        epochs=200,
        specific_model="ResNet50",
        balance: bool = False,
        torchvision_pretrain: bool = False,
        dim_reduction: int = 2,
        tda_steps: int = 51,
        tda_complex="weak_delaunay",
        tda_kernel_density: float = 0.4,
        precomputed_persistence: str = 'index/ph_scores/cifar100/resnet50_weak_delaunay_loss_normalized_51steps_2dim.pkl',
        persistence_importance: str = 'high',
        stratified_sampling: str = 'binned',
        weight_persistence: float = 0.5,
        weight_density: float = 0.5,
        data_score_path: str = 'index/td_mislabel_data_score/cifar100/data-score-all-data.pickle',
        mis_type: str = 'accumulated_margin',   # 'accumulated_margin' or 'nlps'
        mis_ratio: float = 0.5,
        intra_stratified_random: bool = True,
        **kwargs
    ):
        super().__init__(dst_train, args, fraction, random_seed, epochs, specific_model,
                         torchvision_pretrain=torchvision_pretrain, **kwargs)
        self.balance = balance
        self.n_train = len(dst_train)
        self.dim_reduction = dim_reduction
        self.tda_steps = tda_steps
        self.tda_complex = tda_complex
        self.tda_kernel_density = tda_kernel_density
        self.precomputed_persistence = precomputed_persistence
        self.persistence_importance = persistence_importance
        self.stratified_sampling = stratified_sampling
        self.weight_persistence = weight_persistence
        self.weight_density = weight_density
        self.data_score_path = data_score_path
        self.mis_type = mis_type
        self.mis_ratio = mis_ratio
        self.intra_stratified_random = intra_stratified_random

    def before_train(self):
        pass

    def after_loss(self, outputs, loss, targets, batch_inds, epoch):
        pass

    def before_epoch(self):
        pass

    def after_epoch(self):
        pass

    def before_run(self):
        if isinstance(self.model, MyDataParallel):
            self.model = self.model.module

    def num_classes_mismatch(self):
        raise ValueError("num_classes of pretrain dataset does not match that of the training dataset.")

    def while_update(self, outputs, loss, targets, epoch, batch_idx, batch_size):
        if batch_idx % self.args.print_freq == 0:
            print('| Epoch [%3d/%3d] Iter[%3d/%3d]\t\tLoss: %.4f' % (
                epoch, self.epochs, batch_idx + 1, (self.n_pretrain_size // batch_size) + 1, loss.item()))


    def tda_optim(self, xinit, label_id):
        """
        TDA optimization done per "cluster" or label
        Args:
            x: feature embedding for certain label
            custom_map (func): used to optimize for certain properties

        """
        x = torch.from_numpy(xinit).clone().requires_grad_(True)
        adam = torch.optim.Adam([x], lr=0.01)
        losses = []
        for i in tqdm(range(self.tda_steps)):  # gradient steps
            try:
                sm_diff, = mpt.function_rips_signed_measure(
                    x=x,
                    theta=self.tda_kernel_density,
                    degrees=[1],
                    kernel="gaussian",
                    complex=self.tda_complex,
                    safe_conversion=True,
                    dtype=torch.float64,
                    pers_backend='GudhiCohomology',
                    invariant='hilbert',
                )
            except AssertionError:
                return x, 0

            if i == 0:
                print(f'Shape of label {label_id} signed measure points: {sm_diff[0].shape}')
                print(f'Shape of label {label_id} signed measure weights: {sm_diff[1].shape}')

            adam.zero_grad()
            loss = loss_normalized(sm_diff)
            loss.backward()
            adam.step()
            losses.append([loss.detach().numpy()])

        return x, losses

    def calc_tda_persistence(self):
        features, targets = get_features_torchvision(self.args)
        features_2d = run_umap(features, self.dim_reduction)

        # Perform TDA for each dataset cluster (e.g., per label)
        feature_2d_optimized = features_2d.copy()
        if self.args.num_classes is not None:
            n_labels = self.args.num_classes
        else:
            n_labels = int(max(targets)) + 1

        for i in range(0, n_labels):
            mask = (targets == i)
            xinit = features_2d[mask]
            print(xinit.shape)

            start_time = time.time()
            x_optim, losses = self.tda_optim(
                xinit,
                label_id=i,
            )
            end_time = time.time()
            print(f"Time taken for Rips Filtration of target {i}: {end_time - start_time:.2f} seconds")
            feature_2d_optimized[mask] = x_optim.detach().numpy()

        # Determine datapoint movement persistence
        persistence = np.linalg.norm(features_2d - feature_2d_optimized, axis=1)
        persistence_and_labels = np.block([
            [persistence],
            [targets],
        ])

        return persistence_and_labels, features_2d, features

    @staticmethod
    def calc_label_density(features_2d, targets):
        density_all = np.empty([features_2d.shape[0], ])
        n_labels = int(max(targets)) + 1
        for k in tqdm(range(0, n_labels)):
            mask_original = (targets == k)
            x_original = features_2d[mask_original]
            density = custom_map(x_original, requires_grad=False)
            density_all[mask_original] = density
        return density_all

    @staticmethod
    def get_knn_impurity_score(features, labels, k=20):
        """
        Calculates a difficulty score for each sample based on the class purity
        of its k-nearest neighbors in the feature space.

        Args:
            features (np.array): The feature embeddings, shape (num_samples, feature_dim).
            labels (np.array): The ground truth class labels, shape (num_samples,).
            k (int): The number of neighbors to consider.

        Returns:
            np.array: The difficulty score for each sample, shape (num_samples,).
        """
        print('\nRunning knn impurity score...')
        start_time = time.time()
        # Fit the NearestNeighbors model on the features
        nn = NearestNeighbors(n_neighbors=k + 1)
        nn.fit(features)

        # Find the k+1 nearest neighbors for every sample
        distances, indices = nn.kneighbors(features)

        # Calculate the impurity score for each sample
        num_samples = features.shape[0]
        impurity_scores = np.zeros(num_samples)

        for i in range(num_samples):
            own_label = labels[i]
            neighbor_indices = indices[i, 1:]
            neighbor_labels = labels[neighbor_indices]
            num_different_labels = np.sum(neighbor_labels != own_label)
            impurity_scores[i] = num_different_labels / k

        end_time = time.time()
        print(f'Time taken for knn impurity scoring {end_time - start_time:.2f} seconds')
        return impurity_scores


    @staticmethod
    def get_knn_impurity_score_annoy(features, labels, k=20, n_trees=50, metric='angular'):
        """
        Calculates a difficulty score for each sample based on the class purity
        of its k-approximate-nearest neighbors using the Annoy library.

        This is much faster than the exact scikit-learn version for large datasets.

        Args:
            features (np.array): The feature embeddings, shape (num_samples, feature_dim).
            labels (np.array): The ground truth class labels, shape (num_samples,).
            k (int): The number of neighbors to consider.
            n_trees (int): The number of trees to build in the Annoy index.
                           A larger number gives more accuracy but takes longer to build.
            metric (str): The distance metric to use. Can be "angular", "euclidean",
                          "manhattan", "hamming", or "dot".

        Returns:
            np.array: The difficulty score for each sample, shape (num_samples,).
        """
        print('\nRunning approximate-nn impurity score...')
        start_time = time.time()
        num_samples, feature_dim = features.shape
        annoy_index = AnnoyIndex(feature_dim, metric)

        # Add all feature vectors to the index.
        for i in range(num_samples):
            annoy_index.add_item(i, features[i])

        # Build a forest of n_trees. More trees improve precision.
        annoy_index.build(n_trees)

        # Find neighbors and calculate the impurity score for each sample
        impurity_scores = np.zeros(num_samples)
        for i in range(num_samples):
            own_label = labels[i]
            neighbor_indices = annoy_index.get_nns_by_item(i, k + 1)
            neighbor_labels = labels[np.array(neighbor_indices[1:])]
            num_different_labels = np.sum(neighbor_labels != own_label)
            impurity_scores[i] = num_different_labels / k

        end_time = time.time()
        print(f'Time taken for approximate-nn impurity scoring {end_time - start_time:.2f} seconds')
        return impurity_scores


    def finish_run(self):
        if self.precomputed_persistence is None:
            persistence_and_labels, features_2d, features = self.calc_tda_persistence()
            persistence = persistence_and_labels[0]
            targets = persistence_and_labels[1].astype(int)
        else:
            with open(self.precomputed_persistence, 'rb') as f:
                persistence_and_labels = pickle.load(f)
            features_2d = persistence_and_labels['features2d']
            persistence = persistence_and_labels['entropy']
            targets = persistence_and_labels['targets'].astype(int)
        density = self.calc_label_density(
            features_2d,
            targets
        )

        # Mislabel data score
        mis_num = int(self.mis_ratio * self.n_train)
        if self.mis_type == 'accumulated_margin':
            with open(self.data_score_path, 'rb') as f:
                data_score = pickle.load(f)
            data_score, score_index = mislabel_mask(
                data_score=data_score,
                mis_key='accumulated_margin',
                mis_num=mis_num,
                mis_descending=False,
                coreset_key=self.mis_type,
            )
        elif self.mis_type.lower() == 'nlps':
            features, targets = get_features_torchvision(self.args)
            knn_impurity_score = self.get_knn_impurity_score_annoy(
                features,
                targets,
                k=20,
                n_trees=200
            )
            data_score, score_index = mislabel_mask_knn(
                data_score=knn_impurity_score,
                mis_num=mis_num,
                mis_descending=True,
            )

        selection_result, _ = get_idx_persistence_density(
            # rate=self.args.fraction,
            rate=(self.args.fraction / (1.0 - self.mis_ratio)),
            persistence=persistence[score_index],
            persistence_importance=self.persistence_importance,
            density=density[score_index],
            weight_persistence=self.weight_persistence,
            weight_density=self.weight_density,
            stratified=self.stratified_sampling,
            intra_stratified_random=self.intra_stratified_random,
        )
        selection_result = score_index[selection_result]
        return {"indices": selection_result}

    def select(self, **kwargs):
        selection_result = self.run()
        return selection_result