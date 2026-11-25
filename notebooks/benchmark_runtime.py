"""
Wall-clock benchmark of TopoPrune scoring on CIFAR-100 (README, "Runtime and Parallelization").

Times the global step (UMAP of the ResNet-50 embeddings), the local step (per-class persistence optimization) for
several worker counts, and coreset selection with TopoPrune, D2 and Moderate-DS. For each step it reports wall-clock
time, total CPU time (including worker processes) and the average number of busy cores.

    python notebooks/benchmark_runtime.py --data_path ~/datasets/cifar100 --workers 1 8 16 32
    python notebooks/benchmark_runtime.py --data_path ~/datasets/cifar100 --workers 1 8 16 --complex rips
"""
import os
import sys
import json
import time
import argparse
import resource

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reproduce as R  # noqa: E402
from deepcore.methods.methods_utils.topological import compute_topological_scores, run_umap  # noqa: E402


def _cpu_seconds():
    own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def timed(fn):
    wall0, cpu0 = time.time(), _cpu_seconds()
    out = fn()
    wall, cpu = time.time() - wall0, _cpu_seconds() - cpu0
    return out, {'wall_s': round(wall, 1), 'cpu_s': round(cpu, 1), 'avg_busy_cores': round(cpu / wall, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_path', default=None, help='CIFAR-100 root (only needed if the features are not cached)')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 8, 16, 32])
    parser.add_argument('--steps', type=int, default=6, help='persistence optimization steps (Table 20: 6)')
    parser.add_argument('--complex', default='weak_delaunay', choices=['weak_delaunay', 'rips'],
                        help='simplicial complex of the bifiltration (Table 20: weak_delaunay; rips = Vietoris-Rips)')
    parser.add_argument('--out', default=None, help='optional JSON output file')
    args = parser.parse_args()

    feats, targets = R.features('resnet50', args.data_path)
    results = {'cpu_count': os.cpu_count(), 'complex': args.complex, 'steps': args.steps}

    features_2d, results['global_umap'] = timed(lambda: run_umap(feats))
    print('global (UMAP):', results['global_umap'], flush=True)

    reference = None
    for n in args.workers:
        out, r = timed(lambda: compute_topological_scores(features_2d, targets, steps=args.steps,
                                                               complex=args.complex, n_jobs=n))
        reference = out['persistence'] if reference is None else reference
        r['identical_to_first_run'] = bool(np.array_equal(reference, out['persistence']))
        results[f'local_{n}_workers'] = r
        print(f'local ({n} workers):', r, flush=True)

    scores_file = R.CACHE / 'benchmark_scores.pkl'
    R.save_topological_scores(R._slim(out), str(scores_file))
    for method in ['TopoPrune', 'D2', 'Moderate']:
        _, results[f'select_{method}'] = timed(lambda: R.select(method, 0.1, feature_file=R.features_path('resnet50'),
                                                                scores_file=scores_file, seed=0))
        print(f'selection ({method}):', results[f'select_{method}'], flush=True)

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
