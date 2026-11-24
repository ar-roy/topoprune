import abc
import time
import random, math
import torch
import numpy as np
from collections import Counter
from tqdm import tqdm

import copy
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import pairwise_distances


class SamplingMethod(object):
    __metaclass__ = abc.ABCMeta

    @abc.abstractmethod
    def __init__(self, X, y, seed, **kwargs):
        self.X = X
        self.y = y
        self.seed = seed

    def flatten_X(self):
        shape = self.X.shape
        flat_X = self.X
        if len(shape) > 2:
          flat_X = np.reshape(self.X, (shape[0],np.product(shape[1:])))
        return flat_X


    @abc.abstractmethod
    def select_batch_(self):
        return

    def select_batch(self, **kwargs):
        return self.select_batch_(**kwargs)

    def to_dict(self):
        return None


def get_aucpr(coreset, target):
    # step 1, get L2 distance between embeddings
    n_dim = target.shape[1]
    # if target.shape[0] == 0:
    #     print(target)
        # target = np.expand_dims(target, axis=0)

    if coreset.shape[0] == n_dim:
        coreset = np.expand_dims(coreset, axis=0)
    print("Computing AUCpr between %s and %s samples" % (coreset.shape[0], target.shape[0]))

    # print(target.shape, coreset.shape)
    # target = np.expand_dims(target, axis=0)
    # target = np.broadcast_to(target, (n_coreset, n_target, n_dim))
    # coreset = np.broadcast_to(coreset, (n_target, n_coreset, n_dim))
    # target = np.transpose(target, (1, 0, 2))
    # dist = np.linalg.norm(target-coreset, axis=-1)

    min_dists = []
    for i in tqdm(range(target.shape[0])):
        dist = pairwise_distances(np.expand_dims(target[i], axis=0), coreset)
        min_dists.append(np.amin(dist))
    aucpr = np.sum(min_dists)/target.shape[0]
    return aucpr


class kCenterGreedy(SamplingMethod):

  def __init__(self, X, y, seed, metric='euclidean'):
    self.X = X
    self.y = y
    self.flat_X = self.flatten_X()
    self.name = 'kcenter'
    self.features = self.flat_X
    if len(self.features.shape) == 1:
      self.features = self.features.reshape(1, -1)
    self.metric = metric
    self.min_distances = None
    self.n_obs = self.X.shape[0]
    self.already_selected = []

  def update_distances(self, cluster_centers, only_new=True, reset_dist=False):
    """Update min distances given cluster centers.

    Args:
      cluster_centers: indices of cluster centers
      only_new: only calculate distance for newly selected points and update
        min_distances.
      rest_dist: whether to reset min_distances.
    """

    if reset_dist:
      self.min_distances = None
    if only_new:
      cluster_centers = [d for d in cluster_centers
                         if d not in self.already_selected]
    if cluster_centers:
      # Update min_distances for all examples given new cluster center.
      x = self.features[cluster_centers]
      if len(x.shape) == 1:
        x = x.reshape(1, -1)
      dist = pairwise_distances(self.features, x, metric=self.metric)

      if self.min_distances is None:
        self.min_distances = np.min(dist, axis=1).reshape(-1,1)
      else:
        self.min_distances = np.minimum(self.min_distances, dist)

  def select_batch_(self, already_selected, N, **kwargs):
    """
    Diversity promoting active learning method that greedily forms a batch
    to minimize the maximum distance to a cluster center among all unlabeled
    datapoints.

    Args:
      model: model with scikit-like API with decision_function implemented
      already_selected: index of datapoints already selected
      N: batch size

    Returns:
      indices of points selected to minimize distance to cluster centers
    """

    # try:
    #   # Assumes that the transform function takes in original data and not
    #   # flattened data.
    #   print('Getting transformed features...')
    #   self.features = model.transform(self.X)
    #   print('Calculating distances...')
    #   self.update_distances(already_selected, only_new=False, reset_dist=True)
    # except:
    #   print('Using flat_X as features.')
    #   self.update_distances(already_selected, only_new=True, reset_dist=False)

    if N == 0:
      print("Skipping sampling because of 0 budget")
      return []

    new_batch = []
    print("Selecting %s-centers from %s pool" % (N, self.n_obs))
    for _ in range(N):
      if self.already_selected is None:
        # Initialize centers with a randomly selected datapoint
        ind = np.random.choice(np.arange(self.n_obs))
      else:
        ind = np.argmax(self.min_distances)
        # New examples should not be in already selected since those points
        # should have min_distance of zero to a cluster center.
      if self.already_selected:
        assert ind not in self.already_selected, (self.already_selected, ind, self.min_distances)

      self.update_distances([ind], only_new=True, reset_dist=False)
      new_batch.append(ind)
      self.already_selected = new_batch
    print('Maximum distance from cluster centers is %0.2f' % max(self.min_distances), '; selected %s centers' % len(new_batch))
    # self.already_selected = already_selected
    return new_batch


"""Diversity promoting sampling method that uses graph density to determine
 most representative points.

This is an implementation of the method described in
https://www.mpi-inf.mpg.de/fileadmin/inf/d2/Research_projects_files/EbertCVPR2012.pdf
"""
class GraphDensitySampler(SamplingMethod):
    """Diversity promoting sampling method that uses graph density to determine
    most representative points.
    """

    # def __init__(self, X, y, seed, gamma=None, importance_scores=None, n_neighbor=10, graph_mode='product', graph_sampling_mode='absolute',
    #              precomputed_dists=None, precomputed_neighbors=None):
    def __init__(self, X, y, seed, gamma=None, importance_scores=None, args=None):
        self.name = 'graph_density'
        self.X = X
        if self.X is not None:
            self.flat_X = self.flatten_X()
        # Set gamma for gaussian kernel to be equal to 1/n_features
        if gamma is not None:
            self.gamma = gamma
        else:
            self.gamma = 1. / self.X.shape[1]
        self.graph_mode = args.graph_mode
        self.graph_sampling_mode = args.graph_sampling_mode
        # print("Initializing with gamma value %s and median sampling set to %s" % (self.gamma, self.graph_mode))
        if args.precomputed_dists and args.precomputed_neighbors:
            self.precomputed = True
            self.initialize_with_precomputed_graph(args.precomputed_dists, args.precomputed_neighbors, importance_scores, n_neighbor=args.n_neighbor)
        else:
            self.precomputed = False
            self.compute_graph_density(
                n_neighbor=args.n_neighbor,
                importance_scores=importance_scores,
                per_class_graph=args.per_class_graph,
            )

    def initialize_with_precomputed_graph(self, precomputed_dists, precomputed_neighbors, importance_scores, n_neighbor):
        epsilon = 0.0000001
        top_k_distances, top_k_indices = np.load(precomputed_dists)[:, 1:n_neighbor+1], np.load(precomputed_neighbors)[:, 1:n_neighbor+1]
        print("Distances, indices: ", top_k_distances.shape, top_k_indices.shape)
        start_time = time.time()
        importance_scores = importance_scores.numpy()
        self.connect = np.exp(-top_k_distances)*importance_scores[top_k_indices]
        self.distances = top_k_distances
        self.neighbors = top_k_indices
        if self.graph_mode == 'sum':
            self.graph_density = np.sum(self.connect, axis=-1) + importance_scores
        elif self.graph_mode == 'product':
            self.graph_density =  np.sum(self.connect, axis=-1) * importance_scores
        else:
            raise ValueError
        self.starting_density = copy.deepcopy(self.graph_density)
        print("Finished creating graph from precomputed distances in ", time.time() - start_time, "seconds")

    def compute_graph_density(self, n_neighbor=10, importance_scores=None, per_class_graph=False):

        # print("Computing distances for sample with shape:", self.flat_X.shape)
        if not per_class_graph:
            self.distances = pairwise_distances(self.flat_X, self.flat_X)
        # print("Finished computing distances in ", time.time()-start_time, "seconds")
        if importance_scores is not None and self.graph_mode in ['sum', 'product']:
            # if False:
            epsilon = 0.0000001
            # kneighbors graph is constructed using k=10
            n_samples = self.flat_X.shape[0]
            connect = kneighbors_graph(self.flat_X, n_neighbor,p=2)
            connect = connect.todense()
            # median_distance = np.median(np.reshape(connect, (n_samples*n_samples, ))[0, n_samples:], axis=-1).item()
            # mask = np.array(connect < median_distance, dtype=int)
            # connect = np.multiply(connect, mask)
            # Make connectivity matrix symmetric, if a point is a k nearest neighbor of
            # another point, make it vice versa
            neighbors = connect.nonzero()
            inds = zip(neighbors[0], neighbors[1])
            print("%s connected nodes" % len(neighbors[0]))
            # Graph edges are weighted by applying gaussian kernel to manhattan dist.
            # By default, gamma for rbf kernel is equal to 1/n_features but may
            # get better results if gamma is tuned.
            for entry in inds:
                i = entry[0]
                j = entry[1]
                if per_class_graph:
                    distance = pairwise_distances(self.flat_X[[i]], self.flat_X[[j]])  # euclidean
                    distance = distance[0, 0]
                else:
                    distance = self.distances[i, j]
                weight_j = np.exp(-distance) * max(importance_scores[j].item(), epsilon)
                weight_i = np.exp(-distance) * max(importance_scores[i].item(), epsilon)
                connect[i, j] = weight_j
                connect[j, i] = weight_i
            self.connect = connect
            # print(connect)
            # Define graph density for an observation to be sum of weights for all
            # edges to the node representing the datapoint.  Normalize sum weights
            # by total number of neighbors.
            self.graph_density = np.zeros(self.X.shape[0])
            for i in np.arange(self.X.shape[0]):
                if self.graph_mode == 'sum':
                    self.graph_density[i] = connect[i, :].sum() + importance_scores[i].item()
                elif self.graph_mode == 'product':
                    self.graph_density[i] = connect[i, :].sum() * importance_scores[i].item()
                else:
                    raise ValueError
            self.starting_density = copy.deepcopy(self.graph_density)

        elif importance_scores is not None and self.graph_mode == 'median':
            epsilon = 0.0000001
            # kneighbors graph is constructed using k=10
            n_samples = self.flat_X.shape[0]
            connect = kneighbors_graph(self.flat_X, n_neighbor,p=2, mode='distance')
            connect = connect.todense()
            print(connect, connect.shape)
            median_distance = np.median(np.reshape(connect, (n_samples*n_samples, ))[0, n_samples:], axis=-1).item()
            print(median_distance)
            mask = np.array(connect < median_distance, dtype=int)
            print(mask, np.sum(mask))
            connect = np.multiply(connect, mask)
            # Make connectivity matrix symmetric, if a point is a k nearest neighbor of
            # another point, make it vice versa
            weights = np.tile(importance_scores, (n_samples, 1))
            weights = weights + np.tile(np.transpose(np.expand_dims(importance_scores, axis=0)), (1,n_samples))
            weights = np.maximum(weights, np.ones((n_samples, n_samples))*epsilon)
            connect = np.divide(connect, weights) * -1
            connect = np.exp(connect)
            self.connect = np.multiply(connect, mask)
            # Define graph density for an observation to be sum of weights for all
            # edges to the node representing the datapoint.  Normalize sum weights
            # by total number of neighbors.
            self.graph_density = np.squeeze(np.asarray(np.multiply(np.squeeze(np.sum(connect, axis=-1)), importance_scores)))
            self.starting_density = copy.deepcopy(self.graph_density)

        else:
            # kneighbors graph is constructed using k=10
            connect = kneighbors_graph(self.flat_X, n_neighbor,p=2)
            # Make connectivity matrix symmetric, if a point is a k nearest neighbor of
            # another point, make it vice versa
            neighbors = connect.nonzero()
            inds = zip(neighbors[0],neighbors[1])
            connect = connect.todense()
            # Graph edges are weighted by applying gaussian kernel to manhattan dist.
            # By default, gamma for rbf kernel is equal to 1/n_features but may
            # get better results if gamma is tuned.
            for entry in inds:
                i = entry[0]
                j = entry[1]
                # distance = pairwise_distances(self.flat_X[[i]],self.flat_X[[j]]) # euclidean
                # distance = distance[0,0]
                distance = self.distances[i,j]
                weight = np.exp(-distance * self.gamma)
                connect[i,j] = weight
                connect[j,i] = weight
            self.connect = connect
            # Define graph density for an observation to be sum of weights for all
            # edges to the node representing the datapoint.  Normalize sum weights
            # by total number of neighbors.
            self.graph_density = np.zeros(self.X.shape[0])
            for i in np.arange(self.X.shape[0]):
                self.graph_density[i] = connect[i,:].sum() / (connect[i,:]>0).sum()
            self.starting_density = copy.deepcopy(self.graph_density)

    def select_batch_from_precomputed_(self, N, **kwargs):
        # If a neighbor has already been sampled, reduce the graph density
        # for its direct neighbors to promote diversity.
        batch = set()
        # self.graph_density[already_selected] = min(self.graph_density) - 1
        select = np.zeros(self.graph_density.shape[0])
        min_score = np.min(self.graph_density)
        while len(batch) < N:

          selected = np.argmax(self.graph_density)
          if select[selected] == 1:
              self.graph_density[selected] = min_score - 1
              min_score = min_score - 1
              continue
          else:
              select[selected] = 1

          neighbors = self.neighbors[selected]
          if self.graph_sampling_mode == 'absolute':
              self.graph_density[neighbors] = self.graph_density[neighbors] - self.graph_density[selected]
          elif self.graph_sampling_mode == 'weighted':
              self.graph_density[neighbors] = self.graph_density[neighbors] - np.exp(-self.distances[selected] * self.gamma) * self.graph_density[selected]
          else:
              raise ValueError
          batch.add(selected)

          # print('(', selected, ',', round(self.graph_density[selected], 2), ')', end=' | ')
          min_score = min(min_score, np.min(self.graph_density[neighbors]))
          # self.graph_density[list(batch)] = min_score - 1
          if len(batch) % 5000 == 0:
              print("%s/%s" % (len(batch), N))
        return list(batch)

    def select_batch_(self, N, **kwargs):

        if self.precomputed:
            batch = self.select_batch_from_precomputed_(N, **kwargs)
        else:
            # If a neighbor has already been sampled, reduce the graph density
            # for its direct neighbors to promote diversity.
            batch = set()
            # self.graph_density[already_selected] = min(self.graph_density) - 1
            while len(batch) < N:
              selected = np.argmax(self.graph_density)
              if type(self.connect) == dict:
                  pass
              else:
                  neighbors = (self.connect[selected, :] > 0).nonzero()[1]
              if self.graph_sampling_mode == 'absolute':
                  self.graph_density[neighbors] = self.graph_density[neighbors] - self.graph_density[selected]
              elif self.graph_sampling_mode == 'weighted':
                  self.graph_density[neighbors] = self.graph_density[neighbors] - np.exp(-self.distances[selected, neighbors] * self.gamma) * self.graph_density[selected]
              else:
                  raise ValueError
              batch.add(selected)
              # print('(', selected, ',', round(self.graph_density[selected], 2), ')', end=' | ')
              self.graph_density[list(batch)] = min(self.graph_density) - 1
        return list(batch)


def get_median(features, targets):
    # get the median feature vector of each class
    num_classes = len(np.unique(targets, axis=0))
    prot = np.zeros((num_classes, features.shape[-1]), dtype=features.dtype)

    for i in range(num_classes):
        prot[i] = np.median(features[(targets == i).nonzero(), :].squeeze(), axis=0, keepdims=False)
    return prot


def get_distance(features, labels):

    prots = get_median(features, labels)
    prots_for_each_example = np.zeros(shape=(features.shape[0], prots.shape[-1]))

    num_classes = len(np.unique(labels))
    for i in range(num_classes):
        prots_for_each_example[(labels == i).nonzero()[0], :] = prots[i]
    distance = np.linalg.norm(features - prots_for_each_example, axis=1)

    return distance


def bin_allocate(num, bins, mode='uniform', initial_budget=None):
    sorted_index = torch.argsort(bins)
    sort_bins = bins[sorted_index]

    num_bin = bins.shape[0]

    rest_exp_num = num
    budgets = []
    for i in range(num_bin):
        if sort_bins[i] == 0:
            budgets.append(0)
            continue
        # rest_bins = num_bin - i
        rest_bins = torch.count_nonzero(sort_bins[i:])
        if mode == 'uniform':
            avg = rest_exp_num // rest_bins
            cur_num = min(sort_bins[i].item(), avg)
            rest_exp_num -= cur_num
        else:
            avg = initial_budget[sorted_index[i]]
            cur_num = min(sort_bins[i].item(), avg)
            delta = int((avg - cur_num)/max(1, (rest_bins - 1)))
            # print("At index %s, changing budget from %s to %s and reallocating %s to %s bins" % (i, avg, cur_num, delta, rest_bins-1))
            for j in range(i+1, num_bin):
                initial_budget[sorted_index[j]] += delta
        budgets.append(cur_num)

    budgets = torch.tensor(budgets)
    if torch.sum(budgets) < num: # TODO: check again
        delta = num - torch.sum(budgets)
        i = 1
        while delta and i <= num_bin:
            if budgets[-i] < sort_bins[-i]:
                budgets[-i] += 1
                delta -= 1
            i += 1

    rst = torch.zeros((num_bin,)).type(torch.int)
    rst[sorted_index] = torch.tensor(budgets).type(torch.int)

    assert all([b<= r for r, b in zip(bins, rst)]), ([(r.item(),b.item()) for r, b in zip(bins, rst)], bins, [x.item() for x in torch.tensor(budgets)[sorted_index]])
    return rst


def mislabel_mask(data_score, mis_key, mis_num, mis_descending, coreset_key):
    mis_score = data_score[mis_key]
    mis_score_sorted_index = mis_score.argsort(descending=mis_descending)
    hard_index = mis_score_sorted_index[:mis_num]
    print(f'Bad data -> High priority {mis_key}: {data_score[mis_key][hard_index][:15]}')
    print(f'Prune {hard_index.shape[0]} samples.')

    easy_index = mis_score_sorted_index[mis_num:]
    data_score[coreset_key] = data_score[coreset_key][easy_index]

    return data_score, easy_index


def density_sampling(data_score, bins, coreset_num, args, data_embeds=None):
    """ From D2 Pruning """

    if args.sampling_mode == 'graph' and args.coreset_key in ['accumulated_margin']: # TODO: check again
        score = data_score[args.coreset_key]
        min_score = torch.min(score)
        max_score = torch.max(score)
        score = score - min_score
        data_score[args.coreset_key] = score

    hist = np.histogram(bins, bins=np.arange(0, np.amax(bins) + 2, 1))[0]
    n_bins = np.amax(bins) + 1
    bin_pop_density = Counter(hist.tolist())
    print("Frequency of bin counts", bin_pop_density.most_common(20))

    non_empty_bins = np.where(hist != 0)[0]
    print("Skipping %s empty bins in total %s bins" % ((n_bins - non_empty_bins.shape[0]), n_bins))

    strata_num = []
    bin2size = {bin_idx: hist[bin_idx] for bin_idx in non_empty_bins}
    ##### calculate number for each strata #####
    for i in non_empty_bins:
        strata_num.append(bin2size[i])
    strata_num = torch.tensor(strata_num)

    if args.budget_mode == 'density':
        total_num = sum(list(bin2size.values()))
        bin2budget = {bin_idx: math.ceil(bin2size[bin_idx]*coreset_num/total_num) for bin_idx in non_empty_bins}
    elif args.budget_mode == 'uniform':
        budgets = bin_allocate(coreset_num, strata_num)
        bin2budget = {bin_i: budgets[i] for i, bin_i in enumerate(non_empty_bins)}
    elif args.budget_mode == 'confidence':
        confs = data_score['confidence']
        mean_confs = []
        strata_num = []
        for i in non_empty_bins:
            sample_idxs = np.where(bins == i)[0]
            mean_confs.append(1 - torch.mean(confs[sample_idxs]).item())
            strata_num.append(bin2size[i])
        strata_num = torch.tensor(strata_num)
        total_conf = np.sum(mean_confs)
        budgets = [int(n * coreset_num / total_conf) for n in mean_confs]
        print("Initial budget", budgets)
        budgets = bin_allocate(coreset_num, strata_num, mode='confidence', initial_budget=budgets)
        print("Final budget", budgets)
        bin2budget = {bin_idx: budgets[i] for i, bin_idx in enumerate(non_empty_bins)}
    elif args.budget_mode == 'aucpr':
        budgets = bin_allocate(coreset_num, strata_num)
        aucpr_values = []
        min_budgets = {}
        for i, bin_idx in tqdm(enumerate(non_empty_bins), desc='Getting k-centers for aucpr-based budgeting'):
            if budgets[i] == 0:
                aucpr_values.append(0)
                continue
            sample_idxs = np.where(bins == bin_idx)[0]

            if args.sampling_mode == 'random':
                rand_index = np.random.permutation(sample_idxs.shape[0])
                selected_idx = rand_index[:budgets[i]]
            elif args.sampling_mode == 'kcenter':
                sampling_method = kCenterGreedy(X=data_embeds[sample_idxs], y=None, seed=0)
                selected_idx = sampling_method.select_batch_(None, budgets[i])
            elif args.sampling_mode == 'graph':
                if sample_idxs.shape[0] <= 10:
                    selected_idx = np.random.permutation(sample_idxs.shape[0])
                else:
                    sampling_method = GraphDensitySampler(X=None if data_embeds is None else data_embeds[sample_idxs], y=None, gamma=args.gamma, seed=0,
                                                          importance_scores=data_score['forgetting'][sample_idxs], args=args)
                                                          # n_neighbor=args.n_neighbor, graph_mode=args.graph_mode,
                                                          # graph_sampling_mode=args.graph_sampling_mode,
                                                          # precomputed_dists=args.precomputed_dists,
                                                          # precomputed_neighbors=args.precomputed_neighbors
                                                          # )
                    selected_idx = sampling_method.select_batch_(budgets[i])
            else:
                raise ValueError

            kcenters = sample_idxs[selected_idx]
            non_coreset = list(set(sample_idxs.tolist()).difference(set(kcenters.tolist())))
            aucpr = get_aucpr(data_embeds[kcenters], data_embeds[non_coreset])
            aucpr_values.append(aucpr)
            if aucpr == 0:
                min_budgets[bin_idx] = budgets[i]

        print("Initial AUCpr values: ", aucpr_values)
        print("Initial mean AUCpr: ", np.mean(aucpr_values))
        total_aucpr = np.sum(aucpr_values)
        print("Uniform budget", budgets)
        if total_aucpr == 0:
            pass
        else:
            budgets = [int(n * (coreset_num - sum(min_budgets.values())) / total_aucpr) if i not in min_budgets
                   else min_budgets[i] for i, n in enumerate(aucpr_values)]
            print("Initial budget", budgets)
            budgets = bin_allocate(coreset_num, strata_num, mode='aucpr', initial_budget=budgets)
        bin2budget = {bin_idx: budgets[i] for i, bin_idx in enumerate(non_empty_bins)}
    else:
        raise ValueError

    print('Using density sampling...')
    pools = []
    final_idxs = []
    # def get_coreset_for_bin(bins_to_accomplish, final_idxs):
    def get_coreset_for_bin(bin_idx):
        # while True:
        #     try:
        # bin_idx = bins_to_accomplish.get_nowait()
        sample_idxs = np.where(bins == bin_idx)[0]
        pools.append(sample_idxs)
        print("Starting process for label  ", bin_idx, "with %s samples" % len(sample_idxs))
        if len(sample_idxs) > 0:
            if bin2budget[bin_idx] > len(sample_idxs):
                kcenters = np.random.permutation(sample_idxs.shape[0])
            else:
                if args.sampling_mode == 'random':
                    rand_index = np.random.permutation(sample_idxs.shape[0])
                    kcenters = rand_index[:bin2budget[bin_idx]]
                elif args.sampling_mode == 'kcenter':
                    sampling_method = kCenterGreedy(X=data_embeds[sample_idxs], y=None, seed=0)
                    kcenters = sampling_method.select_batch_(None, bin2budget[bin_idx])
                elif args.sampling_mode == 'graph':
                    if sample_idxs.shape[0] <= args.n_neighbor:
                        kcenters = np.random.permutation(sample_idxs.shape[0])
                    else:
                        sampling_method = GraphDensitySampler(X=None if data_embeds is None else data_embeds[sample_idxs], y=None,
                                                              gamma=args.gamma, seed=0,
                                                              importance_scores=data_score[args.coreset_key][
                                                                  sample_idxs], args=args)
                                                              # n_neighbor=args.n_neighbor,
                                                              # graph_mode=args.graph_mode,
                                                              # graph_sampling_mode=args.graph_sampling_mode,
                                                              # precomputed_dists=args.precomputed_dists,
                                                              # precomputed_neighbors=args.precomputed_neighbors
                                                              # )
                        kcenters = sampling_method.select_batch_(bin2budget[bin_idx])
                else:
                    raise ValueError
            kcenters = sample_idxs[kcenters]
        else:
            kcenters = []
        #             final_idxs.append(kcenters.tolist())
        #         else:
        #             continue
        #     except queue.Empty:
        #         break
        # return True
        return kcenters

    # number_of_processes = 1 if len(non_empty_bins) > 50 else 1
    # labels_to_accomplish = Queue()
    # processes = []
    #
    # manager = Manager()
    # final_idxs = manager.list()
    #
    # for bin_idx in non_empty_bins:
    #     labels_to_accomplish.put(bin_idx)
    # # creating processes
    # for w in range(number_of_processes):
    #     p = Process(target=get_coreset_for_bin, args=(labels_to_accomplish, final_idxs))
    #     processes.append(p)
    #     p.start()
    # # completing process
    # for p in processes:
    #     p.join()

    for bin_idx in non_empty_bins:
        kcenters = get_coreset_for_bin(bin_idx)
        final_idxs.append(kcenters.tolist())

    if args.aucpr:
        final_aucpr_values = []
        for pool, selected in zip(pools, final_idxs):
            non_coreset = list(set(pool.tolist()).difference(set(selected.tolist())))
            if len(non_coreset) == 0 or len(selected) == 0:
                aucpr = 0
            else:
                aucpr = get_aucpr(data_embeds[selected], data_embeds[non_coreset])
            final_aucpr_values.append(round(aucpr, 3))
        print("Final AUCpr values: ", final_aucpr_values)
        print("Final mean AUCpr: ", np.mean(final_aucpr_values))

    selected_idxs = []
    for idxs in final_idxs:
        selected_idxs.extend(idxs)
    random.shuffle(selected_idxs)
    if len(selected_idxs) < coreset_num:
        extra_sample_set = list(set(range(len(bins))).difference(set(selected_idxs)))
        selected_idxs = selected_idxs + random.sample(extra_sample_set, k=min(len(extra_sample_set), coreset_num-len(selected_idxs)))

    return selected_idxs[:coreset_num], None