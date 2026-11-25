#!/usr/bin/env bash

# To run in the background:
# nohup bash run_selection_multipers.sh > {output file location} &

# ------ User Arguments ------
gpu=0
data=~/datasets/cifar100/    # Your path to dataset
dataset=CIFAR100
arch=resnet50                # proxy network (resnet18/50/101, efficientnet_b0, efficientnet_v2_m, swin_v2_t/b, vit_l_16)
dim_reduction=2
complex=weak_delaunay
steps=6
workers=8                    # parallel workers for the per-class persistence optimization

# Optional perturbations (Sec. 4.3); set to 0 / empty to disable
latent_noise=0
input_noise=0
corruption=                  # e.g. contrast, motion_blur, frost, jpeg_compression


echo "-----User arguments-----"
echo "gpu=${gpu} arch=${arch} dataset=${dataset} data=${data}"
echo "dim-reduction=${dim_reduction} complex=${complex} steps=${steps} workers=${workers}"
echo "latent_noise=${latent_noise} input_noise=${input_noise} corruption=${corruption}"

extra=()
if [ -n "${corruption}" ]; then extra+=(--corruption "${corruption}"); fi

CUDA_VISIBLE_DEVICES="${gpu}" python -u selection_multipers.py \
    --arch "${arch}" \
    --dataset "${dataset}" \
    --data "${data}" \
    --dim-reduction "${dim_reduction}" \
    --complex "${complex}" \
    --steps "${steps}" \
    --workers "${workers}" \
    --latent-noise "${latent_noise}" \
    --input-noise "${input_noise}" \
    "${extra[@]}"
