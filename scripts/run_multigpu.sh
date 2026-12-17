#!/bin/sh
#COBALT -n 1
#COBALT -t 360
#COBALT -q gpu_v100_smx2
#uses torchrun utility to launch separate processes, one for each GPU
#needs pytorch >1.10
#https://pytorch.org/docs/stable/elastic/run.html#launcher-api
export OMP_NUM_THREADS=1
export HAPI_OPTIMIZE_DDP=0 # required with torch.compile under DDP
export NUM_TRAINERS=4 #number of GPUs to train on
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=$NUM_TRAINERS \
    ./train.py --yaml_config config/conus_5km_24hr_12var_small_v2.yaml
