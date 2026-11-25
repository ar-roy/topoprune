#!/usr/bin/env bash

# To run in the background:
# nohup bash run_main.sh > {output file location} &

# ------ User Arguments ------
gpu=0
selection=TopoPrune          # TopoPrune, D2, CCS, ModerateDS, Uniform, ...
model=ResNet18
dataset=CIFAR100
fraction=0.1                 # fraction of data kept (0.1 = 90% pruning)
balance=False
num_exp=5
epochs=200
batch=128
se=0
data_path=~/datasets/cifar100/                  # Your path to dataset
save_path=./ckpt/cifar100_${selection}_${fraction}  # Your path to save checkpoints

# TopoPrune: precomputed scores from selection_multipers.py (leave empty to compute them on the fly)
topo_scores=index/ph_scores/cifar100/resnet50_weak_delaunay_loss_normalized_51steps_2dim.pkl
# Mislabel ratio for TopoPrune / D2 / CCS (leave empty for the paper default of the dataset and fraction)
mislabel_ratio=


echo "-----User arguments-----"
echo "gpu=${gpu} selection=${selection} model=${model} dataset=${dataset} fraction=${fraction}"
echo "num_exp=${num_exp} epochs=${epochs} batch=${batch} balance=${balance} se=${se}"
echo "data_path=${data_path} save_path=${save_path}"
echo "topo_scores=${topo_scores} mislabel_ratio=${mislabel_ratio}"

extra=()
if [ "${selection}" == "TopoPrune" ] && [ -n "${topo_scores}" ]; then extra+=(--topo_scores "${topo_scores}"); fi
if [ -n "${mislabel_ratio}" ]; then extra+=(--mislabel_ratio "${mislabel_ratio}"); fi

mkdir -p "${save_path}"
CUDA_VISIBLE_DEVICES="${gpu}" python -u main.py \
  --model "${model}" \
  --selection "${selection}" \
  --fraction "${fraction}" \
  --dataset "${dataset}" \
  --data_path "${data_path}" \
  --num_exp "${num_exp}" \
  --epochs "${epochs}" \
  --workers 10 \
  --optimizer SGD \
  -se "${se}" \
  --lr 0.1 \
  --batch "${batch}" \
  --balance "${balance}" \
  -sp "${save_path}" \
  "${extra[@]}"
