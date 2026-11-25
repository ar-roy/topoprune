"""
Topological scoring utilities shared by TopoPrune, the baselines (D2, Moderate-DS), the stand-alone scoring script
(`selection_multipers.py`) and the notebooks.

Pipeline (Sec. 3 of the paper):
    1. `get_features_torchvision`      -> embeddings from an ImageNet-pretrained proxy network
                                          (optionally with input-level Gaussian noise or a CIFAR-C corruption)
    2. `add_latent_noise`              -> optional isotropic latent noise (Sec. 4.3)
    3. `run_umap`                      -> global topology-aware manifold projection
    4. `compute_topological_scores`    -> per-class KDE surprisal (density score) and persistence score
    5. `select_topoprune`              -> (optional mislabel filter) + stratified selection on the unified score
"""
import os
import time
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as torchmodels
import torchvision.transforms as transforms
from sklearn.neighbors import KernelDensity, NearestNeighbors
from tqdm import tqdm

try:  # multipers uses KeOps for kernel density estimates; silence its compilation logs
    import pykeops
    pykeops.set_verbose(False)
except ImportError:
    pass


# ---------------------------------------------------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------------------------------------------------
TORCHVISION_ARCHS = {
    'resnet18': (torchmodels.resnet18, 'ResNet18_Weights', 'IMAGENET1K_V1'),
    'resnet50': (torchmodels.resnet50, 'ResNet50_Weights', 'IMAGENET1K_V2'),
    'resnet101': (torchmodels.resnet101, 'ResNet101_Weights', 'IMAGENET1K_V2'),
    'efficientnet_b0': (torchmodels.efficientnet_b0, 'EfficientNet_B0_Weights', 'IMAGENET1K_V1'),
    'efficientnet_v2_m': (torchmodels.efficientnet_v2_m, 'EfficientNet_V2_M_Weights', 'IMAGENET1K_V1'),
    'swin_v2_t': (torchmodels.swin_v2_t, 'Swin_V2_T_Weights', 'IMAGENET1K_V1'),
    'swin_v2_b': (torchmodels.swin_v2_b, 'Swin_V2_B_Weights', 'IMAGENET1K_V1'),
    'vit_l_16': (torchmodels.vit_l_16, 'ViT_L_16_Weights', 'IMAGENET1K_V1'),
}

# Mislabel ratios (fraction of the training set filtered as likely mislabeled) keyed by *selection fraction*,
# i.e. 0.1 == 90% pruning. Paper Table 20(b); shared by TopoPrune, CCS and D2.
MISLABEL_RATIOS = {
    'cifar10': {0.7: 0.0, 0.5: 0.0, 0.3: 0.1, 0.2: 0.1, 0.1: 0.3},
    'cifar100': {0.7: 0.1, 0.5: 0.2, 0.3: 0.2, 0.2: 0.4, 0.1: 0.5},
    'imagenet': {0.7: 0.0, 0.5: 0.1, 0.3: 0.2, 0.2: 0.2, 0.1: 0.3},
}

# Default training-dynamics scores (AUM / forgetting) used for mislabel filtering, relative to the repo root.
MISLABEL_SCORE_PATHS = {
    'cifar10': 'index/td_mislabel_data_score/cifar10/data-score-all-data.pickle',
    'cifar100': 'index/td_mislabel_data_score/cifar100/data-score-all-data.pickle',
    'imagenet': 'index/td_mislabel_data_score/ImageNet/imagenet-data-score.pt',
}


def default_mislabel_ratio(dataset, fraction):
    """Paper mislabel ratio (Table 20b) for a dataset and selection fraction; 0.0 if not tabulated."""
    table = MISLABEL_RATIOS.get(dataset.lower(), {})
    ratio = table.get(round(float(fraction), 4))
    if ratio is None:
        warnings.warn(f'No tabulated mislabel ratio for {dataset} @ fraction={fraction}; using 0.0.')
        ratio = 0.0
    return ratio


def default_mislabel_score_path(dataset):
    return MISLABEL_SCORE_PATHS.get(dataset.lower())


# ---------------------------------------------------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------------------------------------------------
class _CorruptedDataset(torch.utils.data.Dataset):
    """Applies a CIFAR-C corruption (Hendrycks & Dietterich, 2019) to the raw uint8 image before preprocessing."""

    def __init__(self, base_dataset, corruption, severity, transform):
        self.base_dataset = base_dataset
        self.corruption = corruption
        self.severity = severity
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        from PIL import Image
        from imagecorruptions import corrupt  # optional dependency: pip install imagecorruptions
        img, label = self.base_dataset[idx]
        img = corrupt(np.array(img), corruption_name=self.corruption, severity=self.severity)
        return self.transform(Image.fromarray(np.uint8(img))), label


def load_proxy_network(arch='resnet50'):
    """ImageNet-pretrained torchvision network with its `fc` layer replaced by the identity."""
    arch = (arch or 'resnet50').lower()
    if arch not in TORCHVISION_ARCHS:
        raise ValueError(f'Unknown proxy network "{arch}". Choose from {list(TORCHVISION_ARCHS)}.')
    constructor, weights_enum, weights_name = TORCHVISION_ARCHS[arch]
    model = constructor(weights=getattr(getattr(torchmodels, weights_enum), weights_name))
    model.fc = nn.Identity()
    return model


def get_features_torchvision(args, proxy_network=None, train=True, only_targets=False, input_noise_std=0.0,
                             corruption=None, severity=3, batch_size=512, num_workers=5):
    """
    Extract embeddings of a dataset with an ImageNet-pretrained torchvision network.

    Args:
        args: namespace with `dataset`, `device` and `data_path` (or `data`).
        proxy_network (str): key of `TORCHVISION_ARCHS` (default: resnet50).
        train (bool): use the training split.
        only_targets (bool): skip the forward pass and return only the targets.
        input_noise_std (float): std of pixel-level Gaussian noise added to the [0, 1] image (Sec. 4.3, input noise).
        corruption (str): optional CIFAR-C corruption name, e.g. 'contrast', 'motion_blur', 'frost', 'jpeg_compression'.
        severity (int): CIFAR-C severity level (1-5).
    Returns:
        (features [N, D] np.ndarray or None, targets [N] np.ndarray)
    """
    steps = [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()]
    if input_noise_std > 0:
        from torchvision.transforms import v2
        steps.append(v2.GaussianNoise(mean=0.0, sigma=float(input_noise_std)))
    steps.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    preprocess = transforms.Compose(steps)

    root = getattr(args, 'data_path', None) or getattr(args, 'data', None) or './data'
    dataset_name = args.dataset.lower()
    base_transform = None if corruption is not None else preprocess
    if dataset_name == 'cifar10':
        dataset = torchvision.datasets.CIFAR10(root=root, train=train, download=True, transform=base_transform)
    elif dataset_name == 'cifar100':
        dataset = torchvision.datasets.CIFAR100(root=root, train=train, download=True, transform=base_transform)
    elif dataset_name == 'imagenet':
        dataset = torchvision.datasets.ImageFolder(root=os.path.join(root, 'train' if train else 'val'),
                                                   transform=base_transform)
    else:
        raise ValueError(f'Unsupported dataset for torchvision feature extraction: {args.dataset}')
    if corruption is not None:
        dataset = _CorruptedDataset(dataset, corruption, severity, preprocess)

    if only_targets:
        targets = np.asarray(dataset.targets if hasattr(dataset, 'targets') else dataset.base_dataset.targets)
        return None, targets

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    device = getattr(args, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Extracting {args.dataset} features with pre-trained {proxy_network or "resnet50"}'
          + (f' (input noise std={input_noise_std})' if input_noise_std > 0 else '')
          + (f' (corruption={corruption}, severity={severity})' if corruption else '') + '...')
    model = load_proxy_network(proxy_network).to(device).eval()

    all_features, all_targets = [], []
    start_time = time.time()
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Feature extraction'):
            all_features.append(model(inputs.to(device)).cpu().numpy())
            all_targets.append(labels.numpy())
    features = np.concatenate(all_features, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    print(f'Feature extraction finished: {features.shape} in {time.time() - start_time:.1f}s')
    return features, targets


def load_features(args, proxy_network=None, features_path=None):
    """Load cached features (`.npz` with `features`/`targets`) if `features_path` is given, else extract them."""
    if features_path:
        data = np.load(features_path)
        print(f'Loaded features from {features_path}: {data["features"].shape}')
        return data['features'], data['targets']
    return get_features_torchvision(args, proxy_network=proxy_network)


def add_latent_noise(features, scale, seed=0):
    """Isotropic latent noise (Sec. 4.3): z' = z + eps, eps ~ N(0, (scale * sigma_z)^2), sigma_z = per-sample std."""
    rng = np.random.default_rng(seed)
    sigma = features.std(axis=1, keepdims=True)
    return (features + rng.standard_normal(features.shape).astype(features.dtype) * (scale * sigma)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Global manifold projection and density
# ---------------------------------------------------------------------------------------------------------------------
def run_umap(features, dim=2, n_neighbors=15, min_dist=0.1, metric='cosine', seed=42):
    """UMAP projection (Table 20a hyperparameters). A fixed seed makes UMAP deterministic but single-threaded."""
    import umap
    print(f'Running UMAP (dim={dim}, n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric})...')
    start_time = time.time()
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=dim, metric=metric,
                        random_state=seed)
    features_2d = reducer.fit_transform(features)
    print(f'UMAP finished: {features_2d.shape} in {time.time() - start_time:.1f}s')
    return features_2d


def kde_surprisal(x, bandwidth=0.4):
    """Density score (Eq. 2): negative log Gaussian-KDE density, so higher = rarer."""
    x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    return -KernelDensity(bandwidth=bandwidth).fit(x).score_samples(x)


def custom_map(x, requires_grad=False, bandwidth=0.4):
    """Backwards-compatible alias of `kde_surprisal`."""
    f = kde_surprisal(x, bandwidth)
    return torch.from_numpy(f).requires_grad_(True) if requires_grad else f


def class_density(features_2d, targets, bandwidth=0.4):
    """Class-conditional density score for every sample."""
    density = np.empty(features_2d.shape[0])
    for k in np.unique(targets):
        mask = targets == k
        density[mask] = kde_surprisal(features_2d[mask], bandwidth)
    return density


# ---------------------------------------------------------------------------------------------------------------------
# Local persistence
# ---------------------------------------------------------------------------------------------------------------------
def loss_normalized(sm, norm=1.0):
    pts, weights = sm
    loss = (torch.norm(pts[weights > 0], p=norm, dim=1)).sum() - (torch.norm(pts[weights < 0], p=norm, dim=1)).sum()
    return loss / pts.shape[0]


def persistence_optimization(x_init, steps=6, bandwidth=0.4, complex='weak_delaunay', lr=0.01, verbose=False):
    """
    Optimize a (class-conditional) 2D point cloud with the differentiable function-Rips (density) bifiltration
    signed-measure loss. Returns the optimized points; persistence score = displacement ||x_opt - x_init||.
    """
    import multipers.torch.rips_density as mpt
    x = torch.from_numpy(np.asarray(x_init)).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=lr)
    for _ in tqdm(range(steps), disable=not verbose):
        try:
            sm_diff, = mpt.function_rips_signed_measure(
                x=x, theta=bandwidth, degrees=[1], kernel='gaussian', complex=complex, safe_conversion=True,
                dtype=torch.float64, pers_backend='GudhiCohomology', invariant='hilbert',
            )
        except AssertionError:  # degenerate class (e.g. too few points)
            break
        optimizer.zero_grad()
        loss_normalized(sm_diff).backward()
        optimizer.step()
    return x.detach().numpy()


def _optimize_class(job):
    x_init, steps, bandwidth, complex = job
    torch.set_num_threads(1)
    return persistence_optimization(x_init, steps=steps, bandwidth=bandwidth, complex=complex)


def compute_topological_scores(features_2d, targets, steps=6, bandwidth=0.4, complex='weak_delaunay', n_jobs=1):
    """
    Per-class density and persistence scores on a 2D manifold embedding.

    Returns a dict with `persistence`, `density`, `targets`, `features2d`, `features2doptim`.
    """
    targets = np.asarray(targets).astype(int)
    labels = np.unique(targets)
    jobs = [(features_2d[targets == k], steps, bandwidth, complex) for k in labels]
    start_time = time.time()
    if n_jobs > 1:
        # compile the KeOps kernels once here, so the workers don't race to build them in the shared cache
        persistence_optimization(jobs[0][0], steps=1, bandwidth=bandwidth, complex=complex)
        # one thread per worker process; avoids oversubscribing the CPU with BLAS / OpenMP threads
        for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ.setdefault(var, '1')
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context('spawn')) as pool:
            optimized = list(tqdm(pool.map(_optimize_class, jobs), total=len(jobs), desc='Persistence'))
    else:
        optimized = [_optimize_class(job) for job in tqdm(jobs, desc='Persistence')]
    print(f'Persistence optimization ({steps} steps, {len(labels)} classes) took {time.time() - start_time:.1f}s')

    features_2d_optim = features_2d.copy()
    for k, x_opt in zip(labels, optimized):
        features_2d_optim[targets == k] = x_opt
    return {
        'persistence': np.linalg.norm(features_2d - features_2d_optim, axis=1),
        'density': class_density(features_2d, targets, bandwidth),
        'targets': targets,
        'features2d': features_2d,
        'features2doptim': features_2d_optim,
    }


def save_topological_scores(scores, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(scores, f)
    print(f'Saved topological scores to {path}')


def load_topological_scores(path):
    """Load a score file; older files store the persistence score under the key `entropy`."""
    with open(path, 'rb') as f:
        scores = pickle.load(f)
    if 'persistence' not in scores:
        scores['persistence'] = scores['entropy']
    scores['targets'] = np.asarray(scores['targets']).astype(int)
    return scores


# ---------------------------------------------------------------------------------------------------------------------
# Mislabel filtering
# ---------------------------------------------------------------------------------------------------------------------
def mislabel_mask(data_score, mis_key, mis_num, mis_descending, coreset_key):
    """Training-dynamics filter (e.g. AUM): drop the `mis_num` most likely mislabeled samples."""
    mis_score = data_score[mis_key]
    mis_score_sorted_index = mis_score.argsort(descending=mis_descending)
    print(f'Mislabel filter ({mis_key}): pruning {mis_num} samples.')
    easy_index = mis_score_sorted_index[mis_num:]
    data_score[coreset_key] = data_score[coreset_key][easy_index]
    return data_score, easy_index


def mislabel_mask_knn(data_score, mis_num, mis_descending):
    """Filter on a per-sample score array (e.g. NLPS kNN impurity); returns (kept scores, kept indices)."""
    data_score = torch.as_tensor(data_score)
    mis_score_sorted_index = data_score.argsort(descending=mis_descending)
    print(f'Mislabel filter (score array): pruning {mis_num} samples.')
    easy_index = mis_score_sorted_index[mis_num:]
    return data_score[easy_index], easy_index


def knn_impurity_score(features, labels, k=20, approximate=True, n_trees=200):
    """NLPS: fraction of a sample's k nearest neighbours carrying a different label."""
    start_time = time.time()
    labels = np.asarray(labels)
    if approximate:
        from annoy import AnnoyIndex
        index = AnnoyIndex(features.shape[1], 'angular')
        for i, f in enumerate(features):
            index.add_item(i, f)
        index.build(n_trees)
        neighbors = np.array([index.get_nns_by_item(i, k + 1)[1:] for i in range(len(features))])
    else:
        neighbors = NearestNeighbors(n_neighbors=k + 1).fit(features).kneighbors(features)[1][:, 1:]
    impurity = (labels[neighbors] != labels[:, None]).mean(axis=1)
    print(f'kNN impurity score computed in {time.time() - start_time:.1f}s')
    return impurity


def mislabel_keep_index(n_train, mislabel_ratio, proxy='aum', score_path=None, features=None, targets=None):
    """Indices that survive mislabel filtering. proxy: 'aum' (training dynamics), 'nlps' (kNN impurity) or 'none'."""
    mis_num = int(mislabel_ratio * n_train)
    if proxy == 'none' or mis_num == 0:
        return np.arange(n_train)
    if proxy == 'aum':
        with open(score_path, 'rb') as f:
            data_score = pickle.load(f)
        _, keep = mislabel_mask(data_score, mis_key='accumulated_margin', mis_num=mis_num, mis_descending=False,
                                coreset_key='accumulated_margin')
    elif proxy == 'nlps':
        _, keep = mislabel_mask_knn(knn_impurity_score(features, targets), mis_num=mis_num, mis_descending=True)
    else:
        raise ValueError(f'Unknown mislabel proxy "{proxy}" (use aum, nlps or none).')
    return np.asarray(keep)


# ---------------------------------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------------------------------
def normalize_min_max(data, epsilon=1e-8):
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    return (data - torch.min(data)) / (torch.max(data) - torch.min(data) + epsilon)


def unified_score(persistence, density, alpha=0.5, beta=0.5, persistence_importance='high'):
    """Eq. 5: alpha * Score_pers + beta * (1 - Score_dens), both min-max normalized."""
    p = normalize_min_max(persistence)
    d = normalize_min_max(density)
    if persistence_importance == 'low':
        p = 1.0 - p
    return alpha * p + beta * (1.0 - d)


def get_idx_persistence(rate, persistence, persistence_type='low'):
    sorted_idx = persistence.argsort()
    coreset_size = round(persistence.shape[0] * rate)
    return sorted_idx[:coreset_size] if persistence_type == 'low' else sorted_idx[-coreset_size:]


def stratified_sampling(global_score, local_score, coreset_size, intra_strata_random=False, stratas=50):
    """Bin the global score into equal-width strata and spread the budget as evenly as possible across them."""
    min_score = torch.min(global_score)
    max_score = torch.max(global_score) * 1.0001
    step = (max_score - min_score) / stratas

    def bin_range(k):
        return min_score + k * step, min_score + (k + 1) * step

    strata_num = torch.tensor([torch.logical_and(global_score >= bin_range(i)[0], global_score < bin_range(i)[1]).sum()
                               for i in range(stratas)])

    # allocate budgets, filling the least-populated strata first
    sorted_index = torch.argsort(strata_num)
    remaining, budgets = coreset_size, []
    for i, count in enumerate(strata_num[sorted_index]):
        cur = min(count.item(), remaining // (stratas - i))
        budgets.append(cur)
        remaining -= cur
    allocation = torch.zeros(stratas, dtype=torch.int)
    allocation[sorted_index] = torch.tensor(budgets, dtype=torch.int)

    selected_index = []
    sample_index = torch.arange(global_score.shape[0])
    for i in range(stratas):
        start, end = bin_range(i)
        pool = sample_index[torch.logical_and(global_score >= start, global_score < end)]
        if intra_strata_random:
            order = torch.randperm(pool.shape[0])
        else:
            order = torch.argsort(local_score[pool], descending=True)
        selected_index += pool[order][:allocation[i]].tolist()
    return selected_index, None


def get_idx_persistence_density(rate, persistence, persistence_importance, density, weight_persistence=0.5,
                                weight_density=0.5, stratified='binned', intra_stratified_random=False):
    """
    Select `rate * N` indices on the unified score.

    stratified: 'binned' (score-stratified sampling, default), 'base' (systematic sampling over the ranking)
                or 'none' (top-k).
    intra_stratified_random: sample uniformly within a stratum (True) or by persistence (False).
    Returns (indices, unified score).
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f'Selection rate must be in [0, 1], got {rate}.')
    is_numpy = isinstance(persistence, np.ndarray)
    persistence = torch.as_tensor(persistence).float()
    density = torch.as_tensor(density).float().to(persistence.device)
    if persistence.shape != density.shape:
        raise ValueError(f'persistence {tuple(persistence.shape)} and density {tuple(density.shape)} differ.')

    n_points = persistence.shape[0]
    coreset_size = round(n_points * rate)
    if n_points == 0 or coreset_size == 0:
        empty = torch.tensor([], dtype=torch.long)
        return (empty.numpy() if is_numpy else empty), None

    score = unified_score(persistence, density, weight_persistence, weight_density, persistence_importance)
    sorted_indices = torch.argsort(score, descending=True)
    if stratified == 'base':
        step_size = n_points / coreset_size
        ranks = torch.arange(coreset_size) * step_size + torch.rand(1) * step_size
        ids = sorted_indices[torch.floor(ranks).long().clamp(0, n_points - 1)]
    elif stratified == 'binned':
        local = normalize_min_max(persistence)
        local = local if persistence_importance == 'high' else 1.0 - local
        ids = torch.tensor(stratified_sampling(score, local, coreset_size, intra_stratified_random)[0])
    else:
        ids = sorted_indices[:coreset_size]
    return (ids.numpy(), score) if is_numpy else (ids, score)


def select_topoprune(persistence, density, fraction, keep_index=None, alpha=0.5, beta=0.5,
                     persistence_importance='high', stratified='binned', intra_stratified_random=True):
    """
    TopoPrune selection: after mislabel filtering (`keep_index`), select `fraction * N` samples from the survivors
    by stratified sampling on the unified score. Returns global indices into the training set.
    """
    n_train = len(persistence)
    keep_index = np.arange(n_train) if keep_index is None else np.asarray(keep_index)
    rate = fraction * n_train / len(keep_index)
    ids, _ = get_idx_persistence_density(
        rate=rate, persistence=np.asarray(persistence)[keep_index], density=np.asarray(density)[keep_index],
        persistence_importance=persistence_importance, weight_persistence=alpha, weight_density=beta,
        stratified=stratified, intra_stratified_random=intra_stratified_random,
    )
    return keep_index[ids]
