import time
import random
import torch
import pickle
import argparse
import numpy as np
from collections import Counter

from .earlytrain import EarlyTrain
from ..nets.nets_utils import MyDataParallel
from .methods_utils import (
    mislabel_mask,
    density_sampling,
    GraphDensitySampler,
    load_features,
    default_mislabel_ratio,
    default_mislabel_score_path,
)


# (mislabel ratio, n_neighbor, gamma) per dataset and selection fraction, as used for the paper's D2 baseline.
D2_PRESETS = {
    'cifar10': {0.05: (0.3, 2, 0.0), 0.1: (0.3, 2, 0.0), 0.2: (0.1, 2, 0.0), 0.3: (0.1, 1, 0.1), 0.4: (0.0, 5, 1.0),
                0.5: (0.0, 5, 1.0), 0.6: (0.0, 10, 0.9), 0.7: (0.0, 10, 0.9)},
    'cifar100': {0.05: (0.5, 15, 0.0), 0.1: (0.5, 15, 0.0), 0.2: (0.4, 5, 0.3), 0.3: (0.2, 10, 0.3),
                 0.4: (0.2, 10, 0.8), 0.5: (0.2, 10, 0.8), 0.6: (0.1, 10, 0.9), 0.7: (0.1, 10, 0.9)},
    'imagenet': {0.1: (0.3, 10, 0.0), 0.2: (0.2, 10, 0.1), 0.3: (0.2, 100, 0.3), 0.5: (0.1, 50, 1.0),
                 0.7: (0.0, 50, 1.0)},
}


class D2(EarlyTrain):
    """
    D2 Pruning (Maharana et al., ICLR 2024): message passing over a kNN graph of the embeddings, initialised with
    training-dynamics importance scores, after mislabel filtering.

    When `mislabel_ratio`, `n_neighbor` or `gamma` are None they default to the per-dataset / per-fraction settings
    used in the paper (`D2_PRESETS`).
    """

    def __init__(
        self,
        dst_train,
        args,
        fraction=0.5,
        random_seed=None,
        epochs=200,
        specific_model="ResNet50",
        torchvision_pretrain: bool = False,
        balance: bool = False,
        mislabel_score_path: str = None,
        mislabel_ratio: float = None,
        proxy_arch: str = 'resnet50',
        features_path: str = None,
        coreset_key: str = None,              # 'forgetting' for CIFAR; 'accumulated_margin' for ImageNet-1K
        mis_key: str = None,                  # 'forgetting' for CIFAR; 'accumulated_margin' for ImageNet-1K
        n_neighbor: int = None,
        gamma: float = None,
        stratas: int = 25,
        graph_mode: str = 'sum',
        graph_sampling_mode: str = 'weighted',
        coreset_mode: str = None,             # 'class' for CIFAR; 'graph' for ImageNet-1K
        sampling_mode: str = 'graph',
        budget_mode: str = 'uniform',
        precomputed_dists: str = '',
        precomputed_neighbors: str = '',
        aucpr: bool = False,
        per_class_graph: bool = False,        # True for ImageNet-1K (full-dataset graph is too large)
        **kwargs
    ):
        super().__init__(dst_train, args, fraction, random_seed, epochs, specific_model,
                         torchvision_pretrain=torchvision_pretrain, **kwargs)
        dataset = args.dataset.lower()
        preset_ratio, preset_neighbors, preset_gamma = D2_PRESETS.get(dataset, {}).get(
            round(float(fraction), 4), (default_mislabel_ratio(dataset, fraction), 15, 0.0))
        is_imagenet = dataset == 'imagenet'
        self.balance = balance
        self.n_train = len(dst_train)
        self.data_score_path = mislabel_score_path or default_mislabel_score_path(dataset)
        self.proxy_arch = proxy_arch
        self.feature_path = features_path
        self.coreset_key = coreset_key or ('accumulated_margin' if is_imagenet else 'forgetting')
        self.mis_key = mis_key or ('accumulated_margin' if is_imagenet else 'forgetting')
        self.mis_ratio = preset_ratio if mislabel_ratio is None else mislabel_ratio
        self.n_neighbor = preset_neighbors if n_neighbor is None else n_neighbor
        self.gamma = preset_gamma if gamma is None else gamma
        self.stratas = stratas
        self.graph_mode = graph_mode
        self.graph_sampling_mode = graph_sampling_mode
        self.coreset_mode = coreset_mode or ('graph' if is_imagenet else 'class')
        self.sampling_mode = sampling_mode
        self.budget_mode = budget_mode
        self.precomputed_dists = precomputed_dists
        self.precomputed_neighbors = precomputed_neighbors
        self.aucpr = aucpr
        self.per_class_graph = per_class_graph
        print(f'D2: mislabel ratio={self.mis_ratio}, n_neighbor={self.n_neighbor}, gamma={self.gamma}')

        self.class_dict = {
            key: value for key, value in self.__dict__.items()
            if not key.startswith('__')
               and not callable(value)
               and not callable(getattr(value, "__get__", None))
        }
        self.class_args = argparse.Namespace(**self.class_dict)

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

    def select_coreset(self):

        # load data scores from training 100% data
        with open(self.data_score_path, 'rb') as f:
            data_score = pickle.load(f)

        score_index = None

        if self.coreset_mode == 'class':
            mis_num = int(self.mis_ratio * self.n_train)
            data_score, score_index = mislabel_mask(data_score,
                                                    mis_key=self.mis_key,
                                                    mis_num=mis_num,
                                                    mis_descending=self.mis_key in ['entropy',
                                                                             'forgetting',
                                                                             'el2n', 'ssl'],
                                                    coreset_key=self.coreset_key)
            features, targets = load_features(self.args, self.proxy_arch, self.feature_path)
            if mis_num:
                features = features[score_index]
            if self.budget_mode == 'confidence':
                data_score['confidence'] = data_score['confidence'][score_index]
            targets = np.array(targets)[score_index]
            coreset_index, _ = density_sampling(data_score, targets, self.coreset_size, args=self.class_args,
                                                                 data_embeds=features)
            coreset_index = score_index[coreset_index]

        if self.coreset_mode == 'graph':
            mis_num = int(self.mis_ratio * self.n_train)
            _, score_index = mislabel_mask(data_score, mis_key=self.mis_key,
                                                        mis_num=mis_num,
                                                        mis_descending=self.mis_key in ['entropy',
                                                                                        'forgetting', 'el2n',
                                                                                        'ssl'],
                                                        coreset_key=self.coreset_key)

            features, _ = load_features(self.args, self.proxy_arch, self.feature_path)
            if mis_num:
                features = features[score_index]
            # load data scores from training 100% data
            sampling_method = GraphDensitySampler(X=features, y=None,
                                                  gamma=self.gamma,
                                                  seed=0, importance_scores=data_score[self.coreset_key], args=self.class_args)
            coreset_index = sampling_method.select_batch_(self.coreset_size)
            coreset_index = score_index[coreset_index]

        if len(coreset_index) < self.coreset_size:
            if score_index is not None:
                extra_sample_set = list(set(score_index.tolist()).difference(set(coreset_index.tolist())))
                coreset_index = np.hstack((coreset_index, np.array(random.sample(extra_sample_set,
                                                                                 k=int(min(len(extra_sample_set),
                                                                                           self.coreset_size - len(
                                                                                               coreset_index)))))))
                print("Added extra %s samples" % int(min(len(extra_sample_set), self.coreset_size - len(coreset_index))))
                print(coreset_index.shape)
        
        return coreset_index
    

    def finish_run(self):
        selection_result = self.select_coreset()
        return {"indices": selection_result}

    def select(self, **kwargs):
        selection_result = self.run()
        return selection_result
