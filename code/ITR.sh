#!/bin/bash
#SBATCH -o margin_seed.%j.out
#SBATCH -p inspur
#SBATCH -w inspur-gpu-02
export NCCL_P2P_LEVEL=NVL

checkpoint_path="/home/LAB/niezj/ALBEF/checkpoint/ALBEF.pth"
CUDA_DEVICES_NUM=0,1,2,3
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    --use_env Retrieval.py \
    --config ./configs/Retrieval_flickr.yaml \
    --output_dir output/Retrieval_flickr \
    --checkpoint ${checkpoint_path}