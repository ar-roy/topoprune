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
    get_features_torchvision
)


class D2(EarlyTrain):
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
        data_score_path: str = 'index/td_mislabel_data_score/cifar100/data-score-all-data.pickle',
        feature_path: str = '',
        coreset_key: str = 'forgetting',        # forgetting for cifar10/cifar100; accumulated_margin for imagenet-1k
        mis_key: str = 'accumulated_margin',
        mis_ratio: float = 0.5,
        n_neighbor: int = 15,
        gamma: float = 0.0,
        stratas: int = 25,
        graph_mode: str = 'sum',
        graph_sampling_mode: str = 'weighted',
        coreset_mode: str = 'class',            # 'class' for cifar10/cifar100; 'graph' for imagenet-1k
        sampling_mode: str = 'graph',
        budget_mode: str = 'uniform',
        precomputed_dists: str = '',
        precomputed_neighbors: str = '',
        aucpr: bool = False,
        per_class_graph: bool = False,          # For ImageNet set to True (because full dataset graph too large for ImageNet)
        **kwargs
    ):
        super().__init__(dst_train, args, fraction, random_seed, epochs, specific_model,
                         torchvision_pretrain=torchvision_pretrain, **kwargs)
        self.balance = balance
        self.n_train = len(dst_train)
        self.data_score_path = data_score_path
        self.feature_path = feature_path
        self.coreset_key = coreset_key
        self.mis_key = mis_key
        self.mis_ratio = mis_ratio
        self.n_neighbor = n_neighbor
        self.gamma = gamma
        self.stratas = stratas
        self.graph_mode = graph_mode
        self.graph_sampling_mode = graph_sampling_mode
        self.coreset_mode = coreset_mode
        self.sampling_mode = sampling_mode
        self.budget_mode = budget_mode
        self.precomputed_dists = precomputed_dists
        self.precomputed_neighbors = precomputed_neighbors
        self.aucpr = aucpr
        self.per_class_graph = per_class_graph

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
            features, targets = get_features_torchvision(self.args)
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

            features, _ = get_features_torchvision(self.args)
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
