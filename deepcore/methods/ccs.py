import torch
import pickle

from .earlytrain import EarlyTrain
from .methods_utils.topological import default_mislabel_ratio, default_mislabel_score_path
from ..nets.nets_utils import MyDataParallel


class CCS(EarlyTrain):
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
        mislabel_score_path: str = None,     # None -> index/td_mislabel_data_score/<dataset>/...
        coreset_key: str = 'accumulated_margin',
        mislabel_ratio: float = None,        # None -> paper default (Table 20b)
        **kwargs
    ):
        super().__init__(dst_train, args, fraction, random_seed, epochs, specific_model,
                         torchvision_pretrain=torchvision_pretrain, **kwargs)
        self.balance = balance
        self.n_train = len(dst_train)
        self.data_score_path = mislabel_score_path or default_mislabel_score_path(args.dataset)
        self.coreset_key = coreset_key
        self.mis_ratio = default_mislabel_ratio(args.dataset, fraction) if mislabel_ratio is None else mislabel_ratio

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
    def mislabel_mask(data_score, mis_key, mis_num, mis_descending, coreset_key):
        mis_score = data_score[mis_key]
        mis_score_sorted_index = mis_score.argsort(descending=mis_descending)
        hard_index = mis_score_sorted_index[:mis_num]
        print(f'Bad data -> High priority {mis_key}: {data_score[mis_key][hard_index][:15]}')
        print(f'Prune {hard_index.shape[0]} samples.')

        easy_index = mis_score_sorted_index[mis_num:]
        data_score[coreset_key] = data_score[coreset_key][easy_index]

        return data_score, easy_index

    @staticmethod
    def stratified_sampling(data_score, coreset_key, coreset_num):
        stratas = 50
        print('Using stratified sampling...')
        score = data_score[coreset_key]
        total_num = coreset_num

        min_score = torch.min(score)
        max_score = torch.max(score) * 1.0001
        step = (max_score - min_score) / stratas

        def bin_range(k):
            return min_score + k * step, min_score + (k + 1) * step

        strata_num = []
        ##### calculate number for each strata #####
        for i in range(stratas):
            start, end = bin_range(i)
            num = torch.logical_and(score >= start, score < end).sum()
            strata_num.append(num)

        strata_num = torch.tensor(strata_num)

        def bin_allocate(num, bins):
            sorted_index = torch.argsort(bins)
            sort_bins = bins[sorted_index]

            num_bin = bins.shape[0]

            rest_exp_num = num
            budgets = []
            for i in range(num_bin):
                rest_bins = num_bin - i
                avg = rest_exp_num // rest_bins
                cur_num = min(sort_bins[i].item(), avg)
                budgets.append(cur_num)
                rest_exp_num -= cur_num

            rst = torch.zeros((num_bin,)).type(torch.int)
            rst[sorted_index] = torch.tensor(budgets).type(torch.int)

            return rst

        budgets = bin_allocate(total_num, strata_num)

        ##### sampling in each strata #####
        selected_index = []
        sample_index = torch.arange(data_score[coreset_key].shape[0])

        for i in range(stratas):
            start, end = bin_range(i)
            mask = torch.logical_and(score >= start, score < end)
            pool = sample_index[mask]
            rand_index = torch.randperm(pool.shape[0])
            selected_index += [idx.item() for idx in pool[rand_index][:budgets[i]]]

        return selected_index, None

    def finish_run(self):
        with open(self.data_score_path, 'rb') as f:
            data_score = pickle.load(f)
        mis_num = int(self.mis_ratio * self.n_train)
        data_score, score_index = self.mislabel_mask(
            data_score=data_score,
            mis_key='accumulated_margin',
            mis_num=mis_num,
            mis_descending=False,
            coreset_key=self.coreset_key,
        )
        coreset_num = int(self.fraction * self.n_train)
        coreset_index, _ = self.stratified_sampling(
            data_score=data_score,
            coreset_key=self.coreset_key,
            coreset_num=coreset_num,
        )
        selection_result = score_index[coreset_index]
        return {"indices": selection_result}

    def select(self, **kwargs):
        selection_result = self.run()
        return selection_result
