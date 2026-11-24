#!/usr/bin/env bash

# To run in the background:
# nohup bash run_selection_multipers.sh > {output file location} &

# ------ User Arguments ------
gpu=0
data=~/datasets/cifar100/    # Your path to dataset
dataset=CIFAR100
arch=resnet50
dim_reduction=2
plot=False
complex=weak_delaunay
steps=6
loss=loss_normalized


echo "-----User arguments-----"
echo "gpu=${gpu}"
echo "arch=${arch}"
echo "dataset=${dataset}"
echo "data=${data}"
echo "dim-reduction=${dim_reduction}"
echo "plot=${plot}"
echo "complex=${complex}"
echo "steps=${steps}"
echo "loss=${loss}"


CUDA_VISIBLE_DEVICES="${gpu}" python -u selection_multipers.py \
    --arch "${arch}" \
    --dataset "${dataset}" \
    --data "${data}" \
    --dim-reduction "${dim_reduction}" \
    --complex "${complex}" \
    --steps "${steps}" \
    --loss "${loss}" \
    --plot "${plot}"