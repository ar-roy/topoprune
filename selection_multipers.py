"""
Compute TopoPrune topological scores (density + persistence) for a dataset and save them to `index/ph_scores/`.

The output pickle can be passed to `main.py --selection TopoPrune --topo_scores <file>`.

Examples:
    python selection_multipers.py --dataset CIFAR100 --data ~/datasets/cifar100 --arch resnet50 --steps 6
    python selection_multipers.py --dataset CIFAR100 --data ~/datasets/cifar100 --latent-noise 1.0
    python selection_multipers.py --dataset CIFAR100 --data ~/datasets/cifar100 --corruption frost --severity 3
"""
import os
import argparse

import numpy as np
import torch

from deepcore.methods.methods_utils.topological import (
    get_features_torchvision,
    add_latent_noise,
    run_umap,
    compute_topological_scores,
    save_topological_scores,
)


def parse_args():
    parser = argparse.ArgumentParser(description='TopoPrune topological scoring')
    parser.add_argument('--arch', default='resnet50', help='torchvision proxy network for embeddings')
    parser.add_argument('--data', type=str, default='data', help='dataset root')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--dataset', type=str, default='CIFAR100')
    parser.add_argument('--features', type=str, default=None,
                        help='cached embeddings (.npz with "features" and "targets") instead of --arch')
    parser.add_argument('--save', default='index', help='output root; scores go to <save>/ph_scores/<dataset>/')
    parser.add_argument('--name', default=None, help='output file name (default derived from the settings)')
    parser.add_argument('--seed', type=int, default=42)

    umap_group = parser.add_argument_group('Global manifold projection (UMAP)')
    umap_group.add_argument('--dim-reduction', type=int, default=2, help='projection dimension')
    umap_group.add_argument('--n-neighbors', type=int, default=15)
    umap_group.add_argument('--min-dist', type=float, default=0.1)

    tda_group = parser.add_argument_group('Local persistence (multipers)')
    tda_group.add_argument('--complex', type=str, default='weak_delaunay', help='filtration complex')
    tda_group.add_argument('--density', type=float, default=0.4, help='kernel density bandwidth')
    tda_group.add_argument('--steps', type=int, default=6, help='number of persistence optimization steps')
    tda_group.add_argument('--workers', type=int, default=8, help='parallel workers (one class per job)')

    noise_group = parser.add_argument_group('Robustness experiments (Sec. 4.3)')
    noise_group.add_argument('--latent-noise', type=float, default=0.0,
                             help='isotropic latent noise scale k: z + N(0, (k * sigma_z)^2)')
    noise_group.add_argument('--input-noise', type=float, default=0.0,
                             help='std of pixel-level Gaussian noise added before feature extraction')
    noise_group.add_argument('--corruption', type=str, default=None,
                             help='CIFAR-C corruption (contrast, motion_blur, frost, jpeg_compression, ...)')
    noise_group.add_argument('--severity', type=int, default=3, help='CIFAR-C severity level')
    return parser.parse_args()


def default_name(args):
    suffix = ''
    if args.latent_noise > 0:
        suffix += f'_latent{args.latent_noise:g}'
    if args.input_noise > 0:
        suffix += f'_input{args.input_noise:g}'
    if args.corruption:
        suffix += f'_{args.corruption}{args.severity}'
    return f'{args.arch}_{args.complex}_loss_normalized_{args.steps}steps_{args.dim_reduction}dim{suffix}.pkl'


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.features:
        cached = np.load(args.features)
        features, targets = cached['features'], cached['targets']
    else:
        features, targets = get_features_torchvision(args, proxy_network=args.arch, input_noise_std=args.input_noise,
                                                     corruption=args.corruption, severity=args.severity)
    if args.latent_noise > 0:
        features = add_latent_noise(features, args.latent_noise, seed=args.seed)

    features_2d = run_umap(features, args.dim_reduction, args.n_neighbors, args.min_dist, seed=args.seed)
    scores = compute_topological_scores(features_2d, targets, steps=args.steps, bandwidth=args.density,
                                        complex=args.complex, n_jobs=args.workers)
    save = os.path.join(args.save, 'ph_scores', args.dataset.lower(), args.name or default_name(args))
    save_topological_scores(scores, save)


if __name__ == '__main__':
    main()
