import torch
import numpy as np

from .earlytrain import EarlyTrain
from .methods_utils import load_features
from ..nets.nets_utils import MyDataParallel


class ModerateDS(EarlyTrain):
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
        proxy_arch: str = 'resnet50',
        features_path: str = None,
        **kwargs
    ):
        super().__init__(dst_train, args, fraction, random_seed, epochs, specific_model,
                         torchvision_pretrain=torchvision_pretrain, **kwargs)
        self.balance = balance
        self.proxy_arch = proxy_arch
        self.features_path = features_path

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

    @staticmethod
    def get_median(features, targets):
        # get the median feature vector of each class
        num_classes = len(np.unique(targets, axis=0))
        prot = np.zeros((num_classes, features.shape[-1]), dtype=features.dtype)

        for i in range(num_classes):
            prot[i] = np.median(features[(targets == i).nonzero(), :].squeeze(), axis=0, keepdims=False)
        return prot

    def get_distance(self, features, labels):
        prots = self.get_median(features, labels)
        prots_for_each_example = np.zeros(shape=(features.shape[0], prots.shape[-1]))

        num_classes = len(np.unique(labels))
        for i in range(num_classes):
            prots_for_each_example[(labels == i).nonzero()[0], :] = prots[i]
        distance = np.linalg.norm(features - prots_for_each_example, axis=1)
        return distance

    @staticmethod
    def get_idx(fraction, distance):
        low = 0.5 - fraction / 2
        high = 0.5 + fraction / 2

        sorted_idx = distance.argsort()
        low_idx = round(distance.shape[0] * low)
        high_idx = round(distance.shape[0] * high)

        keep_ids = sorted_idx[low_idx:high_idx]
        return torch.tensor(keep_ids, dtype=torch.long)

    @staticmethod
    def get_idx_balanced(fraction, distance, labels):
        low_percentile = fraction / 2
        high_percentile = 1.0 - (fraction / 2)

        keep_ids = []
        unique_labels = np.unique(labels)
        for c in unique_labels:
            class_mask = (labels == c)
            class_indices = np.where(class_mask)[0]
            class_distances = distance[class_mask]

            num_class_samples = len(class_distances)
            if num_class_samples == 0:
                continue

            sorted_local_indices = class_distances.argsort()
            low_idx_local = round(num_class_samples * low_percentile)
            high_idx_local = round(num_class_samples * high_percentile)

            keep_ids_local = sorted_local_indices[low_idx_local:high_idx_local]
            global_ids_to_keep_for_class = class_indices[keep_ids_local]
            keep_ids.extend(global_ids_to_keep_for_class)

        keep_ids.sort()
        return torch.tensor(keep_ids, dtype=torch.long)

    def finish_run(self):
        features, targets = load_features(self.args, self.proxy_arch, self.features_path)
        distance = self.get_distance(features, targets)
        if self.balance:
            selection_result = self.get_idx_balanced(self.fraction, distance, targets)
        else:
            selection_result = self.get_idx(self.fraction, distance)

        return {"indices": selection_result}

    def select(self, **kwargs):
        selection_result = self.run()
        return selection_result
