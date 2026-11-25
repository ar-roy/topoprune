"""
Helpers shared by the reproduction notebooks (`architecture_ablation.ipynb`, `noise_robustness.ipynb`).

Topological scores come from one of three sources, which use the same file names:

    'paper'      index/ph_scores/cifar100/                 score files used for the paper
    'reference'  results/reference_run/ph_scores/cifar100/  a re-run of this repository's pipeline from scratch
                                                            (features -> UMAP -> persistence optimization), shipped so
                                                            the notebooks do not need the ~1 h of persistence optimization
    'scratch'    cache/ph_scores/cifar100/                  your own re-run, computed on demand

Embeddings are never shipped (several GB); they are extracted on demand and cached in `cache/features/`. The 'scratch'
cache can be filled ahead of time on several GPUs:

    python notebooks/reproduce.py --data_path ~/datasets/cifar100 architectures --gpus 0 1 2 3
    python notebooks/reproduce.py --data_path ~/datasets/cifar100 noise --gpus 0 1 2 3
"""
import io
import os
import sys
import contextlib
import argparse
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from deepcore.methods.methods_utils.topological import (  # noqa: E402
    get_features_torchvision,
    add_latent_noise,
    run_umap,
    compute_topological_scores,
    save_topological_scores,
    load_topological_scores,
    unified_score,
)

CACHE = Path(os.environ.get('TOPOPRUNE_CACHE', REPO / 'cache'))
SCORE_DIRS = {
    'paper': REPO / 'index' / 'ph_scores' / 'cifar100',
    'reference': REPO / 'results' / 'reference_run' / 'ph_scores' / 'cifar100',
    'scratch': CACHE / 'ph_scores' / 'cifar100',
}
SOURCES = tuple(SCORE_DIRS)
PAPER = REPO / 'results' / 'paper'
PAPER_CORESETS = PAPER / 'coresets' / 'noise_robustness_cifar100.npz'

# Architectures of Sec. 4.4 / Appendix C.1 (torchvision, ImageNet-1K weights) and the OpenCLIP models of Table 19.
ARCHS = ['resnet18', 'resnet50', 'resnet101', 'efficientnet_b0', 'efficientnet_v2_m', 'swin_v2_t', 'swin_v2_b',
         'vit_l_16']
CLIP_ARCHS = ['clip_vit_l_14', 'clip_vit_h_14']
ARCH_NAMES = {'resnet18': 'ResNet-18', 'resnet50': 'ResNet-50', 'resnet101': 'ResNet-101',
              'efficientnet_b0': 'EffNet-B0', 'efficientnet_v2_m': 'EffNetV2-M', 'swin_v2_t': 'SwinV2-T',
              'swin_v2_b': 'SwinV2-B', 'vit_l_16': 'ViT-L-16', 'clip_vit_l_14': 'OpenCLIP ViT-L-14',
              'clip_vit_h_14': 'OpenCLIP ViT-H-14'}

# Robustness regimes of Sec. 4.3. Steps follow the archived paper runs (latent: 51, input / corruptions: 6).
NOISE_LEVELS = ['0.25', '1', '4', '8']
CORRUPTIONS = ['contrast', 'motion_blur', 'frost', 'jpeg_compression']
REGIME_STEPS = {'clean': 51, 'latent': 51, 'input': 6, 'corruption': 6}


def _check_source(source):
    if source not in SOURCES:
        raise ValueError(f'source must be one of {SOURCES}, got {source!r}')


def condition_key(regime, level=None):
    """'clean', 'latent1', 'input0.25', 'contrast3', ..."""
    if regime == 'clean':
        return 'clean'
    if regime == 'corruption':
        return f'{level}3'
    return f'{regime}{level}'


def score_name(arch='resnet50', regime='clean', level=None):
    """Relative file name of a score file (identical for the 'paper', 'reference' and 'scratch' sources)."""
    steps = REGIME_STEPS[regime]
    if regime == 'clean':
        return f'architectures/{arch}_weak_delaunay_loss_normalized_{steps}steps_2dim.pkl'
    return f'noise/{arch}_weak_delaunay_loss_normalized_{steps}steps_2dim_{condition_key(regime, level)}.pkl'


# ---------------------------------------------------------------------------------------------------------------------
# Embeddings (always extracted locally and cached in cache/features/)
# ---------------------------------------------------------------------------------------------------------------------
def _ns(data_path, dataset='CIFAR100', device=None):
    return SimpleNamespace(dataset=dataset, data_path=str(Path(data_path).expanduser()),
                           device=device or ('cuda' if torch.cuda.is_available() else 'cpu'))


def feature_key(arch='resnet50', regime='clean', level=None):
    return arch if regime == 'clean' else f'{arch}_{condition_key(regime, level)}'


def features_path(key):
    return CACHE / 'features' / f'{key}.npz'


def features(key, data_path, arch='resnet50', input_noise=0.0, corruption=None, severity=3, seed=0):
    """Embeddings of the CIFAR-100 training set, cached as `cache/features/<key>.npz`."""
    path = features_path(key)
    if not path.exists():
        if data_path is None:
            raise ValueError(f'{path} is not cached: pass the CIFAR-100 root as data_path to extract it.')
        torch.manual_seed(seed)
        f, t = get_features_torchvision(_ns(data_path), proxy_network=arch, input_noise_std=input_noise,
                                        corruption=corruption, severity=severity)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, features=f.astype(np.float32), targets=t)
    data = np.load(path)
    return data['features'], data['targets']


def noisy_features(regime, level, data_path):
    """ResNet-50 embeddings under one of the Sec. 4.3 perturbations (cached)."""
    key = feature_key('resnet50', regime, level)
    if regime == 'clean':
        return features(key, data_path)
    if regime == 'latent':
        path = features_path(key)
        if not path.exists():
            f, t = features('resnet50', data_path)
            np.savez(path, features=add_latent_noise(f, float(level), seed=0), targets=t)
        data = np.load(path)
        return data['features'], data['targets']
    if regime == 'input':
        return features(key, data_path, input_noise=float(level))
    if regime == 'corruption':
        return features(key, data_path, corruption=level, severity=3)
    raise ValueError(regime)


# ---------------------------------------------------------------------------------------------------------------------
# Topological scores
# ---------------------------------------------------------------------------------------------------------------------
def _slim(scores):
    """Keep only what selection and the notebooks use (persistence, density, targets, UMAP coordinates)."""
    return {'persistence': np.asarray(scores['persistence'], dtype=np.float32),
            'density': np.asarray(scores['density'], dtype=np.float32),
            'targets': np.asarray(scores['targets'], dtype=np.int16),
            'features2d': np.asarray(scores['features2d'], dtype=np.float32)}


def _compute_scores(name, arch, regime, level, data_path, n_jobs):
    """UMAP + persistence optimization for one embedding, written to the 'scratch' source."""
    path = SCORE_DIRS['scratch'] / name
    umap_path = CACHE / 'umap' / f'{feature_key(arch, regime, level)}.npy'
    if regime == 'clean':
        feats, targets = features(arch, data_path, arch=arch)
    else:
        feats, targets = noisy_features(regime, level, data_path)
    if umap_path.exists():
        features_2d = np.load(umap_path)
    else:
        features_2d = run_umap(feats)
        umap_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(umap_path, features_2d)
    scores = compute_topological_scores(features_2d, targets, steps=REGIME_STEPS[regime], n_jobs=n_jobs)
    save_topological_scores(_slim(scores), str(path))


def score_file(arch='resnet50', regime='clean', level=None, source='reference', data_path=None, n_jobs=16):
    """Path of a score file from `source`; with 'scratch' it is computed first if it is not cached."""
    _check_source(source)
    name = score_name(arch, regime, level)
    if source == 'paper' and regime == 'clean' and arch == 'resnet50':
        name = Path(name).name  # main-result file (identical to architectures/resnet50_...)
    path = SCORE_DIRS[source] / name
    if not path.exists():
        if source != 'scratch':
            raise FileNotFoundError(path)
        _compute_scores(name, arch, regime, level, data_path, n_jobs)
    return path


def arch_scores(arch, source='reference', data_path=None, n_jobs=16):
    return load_topological_scores(score_file(arch, 'clean', None, source, data_path, n_jobs))


def noise_scores(regime, level=None, source='reference', data_path=None, n_jobs=16):
    return load_topological_scores(score_file('resnet50', regime, level, source, data_path, n_jobs))


def prototype_distance(feats, targets):
    """Euclidean distance to the class-median prototype (the Moderate-DS score)."""
    from deepcore.methods.moderate_ds import ModerateDS
    return ModerateDS.get_distance(ModerateDS.__new__(ModerateDS), feats, targets)


def prototype_distances(source='reference', data_path=None):
    """Per-architecture distance to the class prototype (Fig. 3a). 'scratch' needs the embeddings."""
    _check_source(source)
    if source == 'scratch':
        return {a: prototype_distance(*features(a, data_path, arch=a)) for a in ARCHS}
    return dict(np.load(SCORE_DIRS[source] / 'architectures' / 'prototype_distances.npz'))


def paper_coreset(regime, level, method, fraction):
    """Exact coreset used for the paper's training runs (input noise and corruptions only)."""
    archive = np.load(PAPER_CORESETS)
    name = f'{condition_key(regime, level)}/{method}/{fraction:g}'
    return archive[name] if name in archive.files else None


# ---------------------------------------------------------------------------------------------------------------------
# Coreset selection with the deepcore implementations
# ---------------------------------------------------------------------------------------------------------------------
def topo_unified_score(s, alpha=0.5, beta=0.5):
    return unified_score(s['persistence'], s['density'], alpha, beta).numpy()


class _TrainSetStub:
    """Minimal stand-in for a deepcore training set (methods only need its size and classes)."""

    def __init__(self, n, num_classes):
        self.n, self.classes = n, list(range(num_classes))

    def __len__(self):
        return self.n


def select(method, fraction, feature_file=None, scores_file=None, seed=0, n_train=50000, dataset='CIFAR100',
           verbose=False):
    """Run TopoPrune / D2 / Moderate selection exactly as `main.py` does and return the selected indices."""
    from deepcore.methods import TopoPrune, D2, ModerateDS
    args = SimpleNamespace(dataset=dataset, fraction=fraction, device='cpu', print_freq=20)
    stub = _TrainSetStub(n_train, 100 if dataset == 'CIFAR100' else 10)
    cwd = os.getcwd()
    os.chdir(REPO)  # default mislabel-score paths are relative to the repository root
    log = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    try:
        with log:
            random.seed(seed)
            torch.manual_seed(seed)
            np.random.seed(seed)
            if method == 'TopoPrune':
                idx = TopoPrune(stub, args, fraction, seed, scores_path=str(scores_file)).select()['indices']
            elif method == 'D2':
                idx = D2(stub, args, fraction, seed, features_path=str(feature_file)).select_coreset()
            elif method == 'Moderate':
                idx = ModerateDS(stub, args, fraction, seed, features_path=str(feature_file)).finish_run()['indices']
            else:
                raise ValueError(method)
    finally:
        os.chdir(cwd)
    return np.asarray(idx).astype(np.int64)


def overlap(a, b):
    """|A ∩ B| / |A| for two equally sized coresets."""
    return len(np.intersect1d(a, b)) / len(a)


# ---------------------------------------------------------------------------------------------------------------------
# CLI: fill the 'scratch' cache in parallel across GPUs
# ---------------------------------------------------------------------------------------------------------------------
def _jobs(kind):
    if kind == 'architectures':
        return [('arch', a, '') for a in ARCHS]
    jobs = [('noise', 'clean', '')]
    jobs += [('noise', r, l) for r in ('latent', 'input') for l in NOISE_LEVELS]
    jobs += [('noise', 'corruption', c) for c in CORRUPTIONS]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_path', required=True, help='CIFAR-100 root (downloaded if missing)')
    parser.add_argument('--n_jobs', type=int, default=16, help='CPU workers for persistence optimization per job')
    sub = parser.add_subparsers(dest='cmd', required=True)
    for kind in ('architectures', 'noise'):
        p = sub.add_parser(kind)
        p.add_argument('--gpus', type=int, nargs='+', default=[0])
    one = sub.add_parser('job')
    one.add_argument('kind')
    one.add_argument('name')
    one.add_argument('level', nargs='?', default='')
    args = parser.parse_args()

    if args.cmd == 'job':
        if args.kind == 'arch':
            arch_scores(args.name, 'scratch', args.data_path, args.n_jobs)
        else:
            noise_scores(args.name, args.level or None, 'scratch', args.data_path, args.n_jobs)
        return

    jobs = _jobs(args.cmd)
    if args.cmd == 'noise':  # latent-noise jobs reuse the clean features: extract them first
        noise_scores('clean', None, 'scratch', args.data_path, args.n_jobs)
        jobs = jobs[1:]
    procs = []
    for i, (kind, name, level) in enumerate(jobs):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpus[i % len(args.gpus)]))
        cmd = [sys.executable, __file__, '--data_path', args.data_path, '--n_jobs', str(args.n_jobs), 'job', kind, name]
        procs.append(subprocess.Popen(cmd + ([level] if level else []), env=env))
        if len(procs) >= 2 * len(args.gpus):
            procs.pop(0).wait()
    for p in procs:
        p.wait()


if __name__ == '__main__':
    main()
