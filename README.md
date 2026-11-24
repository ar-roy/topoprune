# TopoPrune: Robust Data Pruning via Unified Latent Space Topology


## Summary
**TopoPrune** is a dataset pruning framework that overcomes the instability of traditional geometric methods by using a dual-scale topological analysis. By combining a _global manifold projection_ with a local importance score derived from _differentiable persistent homology_, it creates coresets that are robust to noisy features and have superior architecture transferability.


## Installation
After cloning the repository, install environmental dependencies, we use Conda below (Anaconda, Miniconda, Mamba etc.), but any package manager should suffice as long as `python>=3.11` is enforced.
```bash
conda create -n topoprune python=3.11

# activate and install dependencies
conda activate topoprune
pip install -r requirements.txt
```

Certain external libraries are needed in order to use the `multipers` library. These are explained in the `multipers` [documentation](https://davidlapous.github.io/multipers/compilation.html), but we summarize what is needed below.
```bash
# more dependencies are needed
conda install llvm-openmp cgal cgal-cpp gmp mpfr eigen cmake -c conda-forge

# mpfree
git clone https://bitbucket.org/mkerber/mpfree/
cd mpfree
cmake .
make
cp mpfree $CONDA_PREFIX/bin/
cd ..

# function_delaunay
git clone https://bitbucket.org/mkerber/function_delaunay/
cd function_delaunay
sed -i "8i find_package(Eigen3 3.3 REQUIRED NO_MODULE)\nlink_libraries(Eigen3::Eigen)\n" CMakeLists.txt
cmake .
make
cp main $CONDA_PREFIX/bin/function_delaunay
cd ..
```


## Datasets
This study includes analyses on three datasets (`cifar10`, `cifar100`, and `ImageNet`). `cifar10` and `cifar100` are installed via `torchvision` within the training and evaluation scripts. To download `ImageNet` run `install_datasets.sh` as follows
```bash
bash install_datasets.sh --help
Usage: install_datasets.sh -a parameterA -b parameterB -c parameterC -d parameterD
        -a Download and install ImageNette?     type:(Y/N)
        -b Download and install mini-ImageNet?  type:(Y/N)
        -c Download and install ImageNet?       type:(Y/N)
        -d Directory path for datasets          type:PATH

# Example for downloading only ImageNet
bash install_datasets.sh -a N -b N -c Y -d /path/to/download/dataset
```


## Run Experiments
Both topological scoring (`run_selection_multipers.sh`) and coreset selection and training (`run_main.sh`) scripts have user arguments 
embedded. Please update these with your I/O information, model selection, and model hyperparameters. You can run these 
scripts in the background with `nohup` or `tmux` depending on your preference.

### Topological Dataset Scoring
```bash
nohup bash run_selection_multipers.sh > /path/to/log/output/ &
```

### Coreset Selection and Training
`TopoPrune` has class variables that should be updated related to the topological scores (`precomputed_persistence`), mislabel data score (`data_score_path`), mislabel type (`mis_type`) and mislabel ratio (`mis_ratio`) which should be changed in the `topoprune.py` file in `deepcore/methods/topoprune.py`.
```bash
nohup bash run_main.sh > /path/to/log/output/ &
```
Mislabel ratios (`mis_ratio`) affect `TopoPrune`, `CCS`, and `D2` coreset methods and use the following ratios dependent on dataset and coreset pruning rates:

| Pruning Rate | CIFAR-10 | CIFAR-100 | ImageNet-1K |
|:------------:|:--------:|:---------:|:-----------:|
|     30%      |    0%    |    10%    |     0%      |
|     50%      |    0%    |    20%    |     10%     |
|     70%      |   10%    |    20%    |     20%     |
|     80%      |   10%    |    40%    |     20%     |
|     90%      |   30%    |    50%    |     30%     |
