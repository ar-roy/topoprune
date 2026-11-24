import torch
from sklearn.neighbors import KernelDensity
import multipers.torch.rips_density as mpt

import os
import time
import numpy as np
import argparse
import pickle
import umap
import pykeops
from tqdm import tqdm

# Local modules
from utils import get_features_torchvision

pykeops.set_verbose(False)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="resnet50", help="architecture for feature embeddings")
    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset", type=str, default="CIFAR100")
    parser.add_argument("--ckpt", type=str, help="path to load model checkpoint")
    parser.add_argument("--save", default="index", help="dir to save pruned image ids")
    parser.add_argument("--dim-reduction", type=int, default=2, help="feature dimensionality reduction")
    parser.add_argument("--plot", type=bool, default=False, help="Plot TDA Optimization?")

    tda_group = parser.add_argument_group("TDA arguments")
    tda_group.add_argument("--complex", type=str, default="rips", help="filtration type")
    tda_group.add_argument("--density", type=float, default=0.4, help="kernel density bandwidth")
    tda_group.add_argument("--loss", type=str, default='loss_pretty_cycles', help="loss function")
    tda_group.add_argument("--steps", type=int, default=51, help="number of optimization steps")
    args = parser.parse_args()

    return args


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


def loss_normalized(sm, norm=1.0):
    pts, weights = sm
    loss = (torch.norm(pts[weights > 0], p=norm, dim=1)).sum() - (torch.norm(pts[weights < 0], p=norm, dim=1)).sum()
    return loss / pts.shape[0]


def tda_optim(args, xinit, label_id):
    """
    Args:
        x: feature embedding for certain label
        custom_map (func): used to optimize for certain properties
    """
    x = torch.from_numpy(xinit).clone().requires_grad_(True)
    adam = torch.optim.Adam([x], lr=0.01)
    losses = []
    for i in tqdm(range(args.steps)):  # gradient steps
        sm_diff, = mpt.function_rips_signed_measure(
            x=x,
            theta=args.density,
            degrees=[1],
            kernel="gaussian",
            complex=args.complex,
            safe_conversion=True,
            dtype=torch.float64,
            pers_backend='GudhiCohomology',
            invariant='hilbert',
        )

        if i == 0:
            print(f'Shape of label {label_id} signed measure points: {sm_diff[0].shape}')
            print(f'Shape of label {label_id} signed measure weights: {sm_diff[1].shape}')

        adam.zero_grad()
        loss = loss_normalized(sm_diff)
        loss.backward()
        adam.step()
        losses.append([loss.detach().numpy()])

    return x, losses


def run_umap(features, dim=2):
    print("Running UMAP for dimensionality reduction...")
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=dim,
        metric='cosine',
        random_state=42
    )
    start_time = time.time()
    features_2d = reducer.fit_transform(features)
    end_time = time.time()
    print(f"UMAP finished. Output shape: {features_2d.shape}")
    print(f"Time taken for UMAP: {end_time - start_time:.2f} seconds")
    return features_2d


def main():
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)

    tda_optim_dir = os.path.join(args.save, 'ph_scores', args.dataset, "")
    os.makedirs(tda_optim_dir, exist_ok=True)

    # Grab features and perform manifold projection
    features, targets = get_features_torchvision(args, proxy_network=args.arch)
    features_2d = run_umap(features, args.dim_reduction)

    # Perform TDA for each dataset cluster (e.g., per label)
    feature_2d_optimized = features_2d.copy()
    nlabels = int(max(targets)) + 1
    print(f'Number of labels: {nlabels}')
    density = np.empty([features_2d.shape[0],])
    for i in range(0, nlabels):
        mask = (targets == i)
        xinit = features_2d[mask]
        print(f'Input size: {xinit.shape}')

        start_time = time.time()
        x_optim, losses = tda_optim(
            args,
            xinit,
            label_id=i,
        )

        end_time = time.time()
        print(f"Time taken for Rips Filtration of target {i}: {end_time - start_time:.2f} seconds")
        feature_2d_optimized[mask] = x_optim.detach().numpy()

        density_i = custom_map(xinit, requires_grad=False)
        density[mask] = density_i

    # Determine datapoint movement persistence
    persistence = np.linalg.norm(features_2d - feature_2d_optimized, axis=1)

    # Save all computing information as numpy arrays within a dictionary
    tda_optim_dict = {
        'entropy': persistence,
        'density': density,
        'targets': targets.astype(int),
        'features2d': features_2d,
        'features2doptim': feature_2d_optimized,
    }
    save = os.path.join(
        args.save, 'ph_scores', args.dataset.lower(),
        f"{args.arch}_{args.complex}_{args.loss}_{args.steps}steps_{args.dim_reduction}dim.pkl"
    )
    with open(save, "wb") as file:
        pickle.dump(tda_optim_dict, file)
    print(f'Saved TopoPrune scores to {save}')
    print("Done.")


if __name__ == "__main__":
    main()
