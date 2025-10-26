#!/bin/bash
#SBATCH --job-name=vlm_training
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=yxing2@ufl.edu
#SBATCH --reservation=cvpr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=23
#SBATCH --mem=310gb
#SBATCH --time=120:00:00
#SBATCH --output=vlm_training_%j.log
#SBATCH --partition=hpg-b200
#SBATCH --gpus=8
#SBATCH --gpus-per-task=8

# Debug info
echo "SLURM_JOB_NODELIST = $SLURM_JOB_NODELIST"
pwd; hostname; date

# Load required modules
module load conda/25.7.0 cuda/12.8.1 gcc/12.2.0

# Activate your conda environment
eval "$(conda shell.bash hook)"
conda activate vlmb200
export PYTHONPATH="/blue/kgong/yxing2/Sa2VA-main:$PYTHONPATH"
# Navigate to project directory
cd /blue/kgong/yxing2/Sa2VA-main

# Config file and training script
CONFIG="projects/llava_sam2/configs/sa2va_4b_vlm_mixer_combined.py"
TRAIN_SCRIPT="tools/train.py"

# Pick a free port for torchrun
MASTER_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

echo "Primary node: $(hostname)"
echo "Primary TCP port: $MASTER_PORT"

# Run training with torchrun
torchrun --nproc_per_node=8 \
         --nnodes=1 \
         --node_rank=0 \
         --master_addr=$(hostname -s) \
         --master_port=$MASTER_PORT \
         $TRAIN_SCRIPT $CONFIG \
         --launcher pytorch \
         --deepspeed deepspeed_zero2
