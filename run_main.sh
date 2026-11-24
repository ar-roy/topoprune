#!/usr/bin/env bash

# To run in the background:
# nohup bash run_train_simple.sh > {output file location} &

# ------ User Arguments ------
gpu=2
selection=D2
model=ResNet18
dataset=CIFAR100
fraction=0.1
balance=False
num_exp=1
epochs=5
batch=128
se=0
data_path=~/datasets/cifar100/                  # Your path to dataset
save_path=~/Repos/topoprune-anon/test_ckpt      # Your path to save checkpoints


echo "-----User arguments-----"
echo "gpu=${gpu}"
echo "selection=${selection}"
echo "model=${model}"
echo "dataset=${dataset}"
echo "fraction=${fraction}"
echo "num_exp=${num_exp}"
echo "epochs=${epochs}"
echo "batch=${batch}"
echo "data_path=${data_path}"
echo "balance=${balance}"
echo "se=${se}"
echo "save_path=${save_path}"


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
  -sp "${save_path}"
