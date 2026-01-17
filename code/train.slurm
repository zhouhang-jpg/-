#!/bin/bash
# 查看作业进度地址 http://192.168.5.201/slurm/
#### srun -p inspur -w inspur-gpu-05 nvidia-smi
# 作业名(-J)
#SBATCH --job-name=hhl-test-train
# 指定分区(-p) dell/inspur/cpu
#SBATCH --partition=inspur
# 重定向输出(-o)
#SBATCH --output=logs/hhl-slurm-%j-log.out
# 错误信息(-e)
#SBATCH --error=logs/hhl-slurm-%j-error.out
# 邮件通知
#SBATCH --mail-type=all
#SBATCH --mail-user=lerogo@163.com
# CPU
#SBATCH --ntasks=4
# 所需资源
####SBATCH --gres=gpu:V100:4
# 节点选择(-w)
#SBATCH --nodelist=inspur-gpu-08

# 所需节点数(-N) number of nodes on which to run (N = min[-max])
####SBATCH --nodes=N
# 时间限制(-t)
####SBATCH --time=minutes

which python && nvidia-smi

echo -e "开始运行训练\n"

export NCCL_P2P_LEVEL=NVL

checkpoint_path="/home/LAB/huanghl/act-test/albef/albef/output/hhl_test/Pretrain_random_1m_10l/checkpoint_09.pth"
#export CUDA_DEVICES_NUM=1,3
export CUDA_VISIBLE_DEVICES=0,1,2,3

python -m torch.distributed.launch \
    --master_port='29505' \
    --nproc_per_node=4 \
    --use_env Retrieval.py \
    --config ./configs/Retrieval_flickr.yaml \
    --output_dir output/hhl_test/Pretrain_random_1m_10l/flickr \
    --checkpoint ${checkpoint_path}
#--config ./configs/Retrieval_flickr.yaml \
#    --output_dir output/Retrieval_flickr_hhl_result_10_28 \
echo -e "结束运行训练\n"