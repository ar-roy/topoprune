import torch
from sklearn.neighbors import KernelDensity
import multipers.torch.rips_density as mpt
from multipers.plots import plot_signed_measure

import os, sys
import time
import numpy as np
import argparse
import pickle
import umap
import pykeops
import matplotlib.pyplot as plt
from tqdm import tqdm

import torchvision
import torchvision.models as torchmodels
import torchvision.transforms as transforms
import torch.nn as nn
import time

# torch.autograd.set_detect_anomaly(True)
pykeops.set_verbose(False)


def loss_normalized(sm, norm=1.0):
    pts, weights = sm
    loss = (torch.norm(pts[weights > 0], p=norm, dim=1)).sum() - (torch.norm(pts[weights < 0], p=norm, dim=1)).sum()
    return loss / pts.shape[0]


def custom_map(x, requires_grad=True, bandwidth=0.4):
    if torch.is_tensor(x):
        f = - (KernelDensity(bandwidth=bandwidth)
               .fit(x.detach().numpy())
               .score_samples(x.detach().numpy()))  # minus to reverse the order.
    else:
        f = - (KernelDensity(bandwidth=bandwidth)
               .fit(x)
               .score_samples(x))  # minus to reverse the order.
    if requires_grad:
        f = f.clone().detach().requires_grad_(True)
    return f


def run_umap(features, dim):
    print("Running UMAP for dimensionality reduction (2D)...")
    reducer = umap.UMAP(n_neighbors=15,     # Controls local vs global structure (default 15)
                        min_dist=0.1,       # Controls how tightly points are packed (default 0.1)
                        n_components=dim,   # Reduce to 2 dimensions for plotting
                        metric='cosine',    # Cosine distance often works well for high-dim embeddings
                        random_state=42)    # For reproducible results, this kills parallelism (n_jobs) however!
    start_time = time.time()
    features_2d = reducer.fit_transform(features)
    end_time = time.time()
    print(f"UMAP finished. Output shape: {features_2d.shape}")
    print(f"Time taken for UMAP: {end_time - start_time:.2f} seconds")
    return features_2d


def get_features_torchvision(args, proxy_network=None, train=True, only_targets=False):
    # Most torchvision networks are trained on ImageNet, which typically expects inputs of size 224x224
    # Also use ImageNet normalization even for cifar inputs since networks trained on ImageNet
    preprocess = transforms.Compose([
        transforms.Resize(256),  # Resize smaller edge to 256
        transforms.CenterCrop(224),  # Crop center 224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Loading {args.dataset} train set...")
    if args.dataset.lower() == "cifar10":
        trainset = torchvision.datasets.CIFAR10(root=args.data_path, train=train,
                                               download=True, transform=preprocess)
    elif args.dataset.lower() == 'cifar100':
        trainset = torchvision.datasets.CIFAR100(root=args.data_path, train=train,
                                                download=True, transform=preprocess)
    elif args.dataset.lower() == 'imagenet':
        trainset = torchvision.datasets.ImageFolder(root=args.data_path, transform=preprocess)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=512,
                                              shuffle=False, num_workers=5)

    # Load torchvision network (default is resnet50)
    print(f"\nLoading pre-trained {proxy_network.lower() if proxy_network is not None else 'resnet50'} model...")
    if proxy_network is None:
        # Use ResNet50 as baseline network if no small proxy network given
        weights = torchmodels.ResNet50_Weights.IMAGENET1K_V2
        model = torchmodels.resnet50(weights=weights)
    elif proxy_network.lower() == 'resnet18':
        weights = torchmodels.ResNet18_Weights.IMAGENET1K_V1
        model = torchmodels.resnet18(weights=weights)
    elif proxy_network.lower() == 'resnet50':
        weights = torchmodels.ResNet50_Weights.IMAGENET1K_V2
        model = torchmodels.resnet50(weights=weights)
    elif proxy_network.lower() == 'resnet101':
        weights = torchmodels.ResNet101_Weights.IMAGENET1K_V2
        model = torchmodels.resnet101(weights=weights)
    elif proxy_network.lower() == 'efficientnet_b0':
        weights = torchmodels.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = torchmodels.efficientnet_b0(weights=weights)
    elif proxy_network.lower() == 'efficientnet_v2_m':
        weights = torchmodels.EfficientNet_V2_M_Weights.IMAGENET1K_V1
        model = torchmodels.efficientnet_v2_m(weights=weights)
    elif proxy_network.lower() == 'swin_v2_t':
        weights = torchmodels.Swin_V2_T_Weights.IMAGENET1K_V1
        model = torchmodels.swin_v2_t(weights=weights)
    elif proxy_network.lower() == 'swin_v2_b':
        weights = torchmodels.Swin_V2_B_Weights.IMAGENET1K_V1
        model = torchmodels.swin_v2_b(weights=weights)
    elif proxy_network.lower() == 'vit_l_16':
        weights = torchmodels.ViT_L_16_Weights.IMAGENET1K_V1
        model = torchmodels.vit_l_16(weights=weights)


    # Extract penultimate layer features
    # replace the 'fc' layer with an Identity layer to grab its input.
    model.fc = nn.Identity()
    model = model.to(args.device)
    model.eval()

    all_features = []
    all_targets = []
    start_time = time.time()
    with torch.no_grad():
        for data in tqdm(trainloader, desc="Penultimate Layer Feature Extraction"):
            inputs, labels = data
            inputs = inputs.to(args.device)
            # labels = labels.to(args.device) # Labels needed on CPU for numpy conversion later

            if only_targets:
                feature = None
                all_features.append(feature)
            else:
                feature = model(inputs)
                all_features.append(feature.cpu().numpy())  # Move features to CPU before converting to numpy
            all_targets.append(labels.numpy())

    # Concatenate all batches
    if only_targets:
        features = all_features
    else:
        features = np.concatenate(all_features, axis=0)
        print(f"Feature extraction finished. Shape: {features.shape}")
    targets = np.concatenate(all_targets, axis=0)
    end_time = time.time()
    print(f"Time taken for feature extraction: {end_time - start_time:.2f} seconds")

    return features, targets


def normalize_min_max(data, epsilon=1e-8):
    # Ensure data is a tensor for torch operations
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)

    min_val = torch.min(data)
    max_val = torch.max(data)
    range_val = max_val - min_val

    # Add epsilon for numerical stability if all values are the same
    normalized = (data - min_val) / (range_val + epsilon)
    return normalized


def get_idx_persistence(rate, persistence, persistence_type='low'):
    sorted_idx = persistence.argsort() # argsort sorts in ascending eg (0.0, ..., 32.6)
    coreset_size = round(persistence.shape[0] * rate)

    # Low persistence samples are more important
    if persistence_type == 'low':
        ids = sorted_idx[:coreset_size]
    # High persistence samples are more important
    elif persistence_type == 'high':
        ids = sorted_idx[-coreset_size:]

    return ids


def mislabel_mask(data_score, mis_key, mis_num, mis_descending, coreset_key):
    mis_score = data_score[mis_key]
    mis_score_sorted_index = mis_score.argsort(descending=mis_descending)
    hard_index = mis_score_sorted_index[:mis_num]
    print(f'Bad data -> High priority {mis_key}: {data_score[mis_key][hard_index][:15]}')
    print(f'Prune {hard_index.shape[0]} samples.')

    easy_index = mis_score_sorted_index[mis_num:]
    data_score[coreset_key] = data_score[coreset_key][easy_index]

    return data_score, easy_index


def mislabel_mask_knn(data_score, mis_num, mis_descending):
    data_score = torch.from_numpy(data_score)
    mis_score_sorted_index = data_score.argsort(descending=mis_descending)
    hard_index = mis_score_sorted_index[:mis_num]
    print(f'Bad data -> High priority: {data_score[hard_index][:15]}')
    print(f'Prune {hard_index.shape[0]} samples.')

    easy_index = mis_score_sorted_index[mis_num:]
    data_score = data_score[easy_index]

    return data_score, easy_index


def stratified_sampling(global_score, local_score, coreset_size, intra_strata_random=False):
    stratas = 50
    print('Using stratified sampling...')
    total_num = coreset_size

    min_score = torch.min(global_score)
    max_score = torch.max(global_score) * 1.0001
    step = (max_score - min_score) / stratas

    def bin_range(k):
        return min_score + k * step, min_score + (k + 1) * step

    strata_num = []
    # Calculate number for each strata
    for i in range(stratas):
        start, end = bin_range(i)
        num = torch.logical_and(global_score >= start, global_score < end).sum()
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
    print(budgets)

    # Sampling in each strata
    selected_index = []
    sample_index = torch.arange(global_score.shape[0])

    for i in range(stratas):
        start, end = bin_range(i)
        mask = torch.logical_and(global_score >= start, global_score < end)
        pool = sample_index[mask]

        if intra_strata_random:
            rand_index = torch.randperm(pool.shape[0])
            selected_index += [idx.item() for idx in pool[rand_index][:budgets[i]]]
        else:
            local_pool = local_score[pool]
            local_index = torch.argsort(local_pool, descending=True)
            selected_index += [idx.item() for idx in pool[local_index][:budgets[i]]]

    return selected_index, None


def get_idx_persistence_density(
    rate,
    persistence,
    persistence_importance,
    density,
    weight_persistence=0.5,
    weight_density=0.5,
    stratified='binned',
    intra_stratified_random=False,
    ):
    """
    Selects indices of coreset samples based on a combined score favoring
    combination of either high or low persistence and low density.

    Args:
        rate (float):
            Fraction of the coreset size (e.g., 0.1 for 10%). Must be between 0.0 and 1.0.
        persistence (torch.Tensor or np.ndarray):
            Score for each point indicating its persistence/movement. Higher values are assumed to be 'higher persistence'.
        density (torch.Tensor or np.ndarray):
            Score for each point indicating its local density. Higher values are assumed to mean 'denser'.
        weight_persistence (float):
            Weight for the normalized persistence term in the combined score.
        weight_density (float):
            Weight for the normalized inverse density term in the combined score.
            Higher values give more importance to low density.
        stratified (str): ['base', 'binned', 'none'].
            'base' stratification uses stratification sampling at i-th steps across score.
            'binned' uses ranks of score for global score and persistence as importance for local score.
        intra_stratified_random (bool):
            True performs random sampling within strata.
            False uses the "local" score to determine sampling within a strata

    Returns:
        torch.Tensor: Indices of the points to keep, sorted by score (best first).
    """

    if not (0.0 <= rate <= 1.0):
        raise ValueError("keep_rate must be between 0.0 and 1.0")

    is_numpy = False
    if isinstance(persistence, np.ndarray):
        persistence = torch.from_numpy(persistence).float()
        is_numpy = True
    if isinstance(density, np.ndarray):
        density = torch.from_numpy(density).float()

    if isinstance(persistence, torch.Tensor) and isinstance(density, torch.Tensor):
        if persistence.device != density.device:
            try:
                density = density.to(persistence.device)
            except Exception as e:
                 raise RuntimeError(f"Could not move density tensor to device {persistence.device}: {e}")
    elif not (isinstance(persistence, torch.Tensor) and isinstance(density, torch.Tensor)):
         raise TypeError("Inputs 'persistence' and 'density' must be PyTorch Tensors or NumPy arrays.")

    if persistence.shape != density.shape:
        raise ValueError(f"Shapes of 'persistence' ({persistence.shape}) and 'density' ({density.shape}) must match.")

    n_points = persistence.shape[0]
    if n_points == 0:
        return torch.tensor([], dtype=torch.long) if not is_numpy else np.array([], dtype=np.int64)

    # Handle edge cases for prune rate
    if rate == 1.0:
        pass
    if rate == 0.0:
        return torch.tensor([], dtype=torch.long) if not is_numpy else np.array([], dtype=np.int64)


    # Normalize inputs to [0, 1] range
    persistence_norm = normalize_min_max(persistence)
    density_norm = normalize_min_max(density)

    # Calculate combined 'importance' score
    if persistence_importance == 'low':
        # Higher score = more important (low persistence, high density)
        importance_score = (weight_persistence * (1.0 - persistence_norm)) + (weight_density * (1.0 - density_norm))
    elif persistence_importance == 'high':
        # Higher score = more important (high persistence, high density)
        importance_score = (weight_persistence * persistence_norm) + (weight_density * (1.0 - density_norm))

    # Select top indices based on score
    coreset_size = round(n_points * rate)
    sorted_indices = torch.argsort(importance_score, descending=True)

    if stratified == 'base':
        # Stratified sampling across ranks
        step_size = n_points / coreset_size
        random_offset = torch.rand(1) * step_size
        sampled_ranks_float = torch.arange(coreset_size) * step_size + random_offset
        sampled_ranks_int = torch.floor(sampled_ranks_float).long().clamp(0, n_points - 1)
        ids = sorted_indices[sampled_ranks_int]

    elif stratified == 'binned':
        # Local/Global stratified sampling
        if persistence_importance == 'high':
            ids, _ = stratified_sampling(
                global_score=importance_score,
                local_score=persistence_norm,
                coreset_size=coreset_size,
                intra_strata_random=intra_stratified_random,
            )
        elif persistence_importance == 'low':
            ids, _ = stratified_sampling(
                global_score=importance_score,
                local_score=(1.0 - persistence_norm),
                coreset_size=coreset_size,
                intra_strata_random=intra_stratified_random,
            )
        ids = torch.tensor(ids)

    else:
        # Select the indices with the highest importance scores
        ids = sorted_indices[:coreset_size]

    if is_numpy:
        return ids.numpy(), importance_score
    else:
        return ids, importance_score
