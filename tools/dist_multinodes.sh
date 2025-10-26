#!/bin/bash
#SBATCH --wait-all-nodes=1
#SBATCH --job-name=vlm_training      # Job name\
#SBATCH --mail-type=BEGIN,END,FAIL         # Mail events (NONE, BEGIN, END, FAIL, ALL)\
#SBATCH --mail-user=yxing2@ufl.edu    # Where to send mail	\
#SBATCH --nodes=2                    # number of nodes	\
#SBATCH --ntasks=2                 # n-tasks = nnodes		\
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8            # Number of CPU cores per ta2sk\
#SBATCH --mem=300gb                    # Job memory request\
#SBATCH --time=100:00:00              # Time limit hrs:min:sec\
#SBATCH --output=parallel_%j.log     # Standard output and error log\
#SBATCH --partition=hpg-b200
#SBATCH --gpus=16                    # total gpus of all nodes
#SBATCH --gpus-per-task=8          # ngpus / ntasks

export NCCL_DEBUG=INFO

PT_LAUNCH_UTILS_PATH="/home/yxing2"
source "${PT_LAUNCH_UTILS_PATH}/pt_multinode_helper_funcs.sh"

echo "SLURM_JOB_NODELIST = $SLURM_JOB_NODELIST"

init_node_info

pwd; hostname; date

module load conda/24.7.1 cuda/12.8.1 gcc/12.2.0

conda activate vlmb200

cd /blue/kgong/yxing2/Sa2VA-main/

FILE="train"
CONFIG="projects/llava_sam2/configs/sa2va_4b_vlm_mixer_CT_RATE.py"
# GPUS_PER_NODE=${GPUS_PER_NODE:-2}
# NNODES=${SLURM_JOB_NUM_NODES}
# NODE_RANK=${SLURM_NODEID}
# MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
# MASTER_PORT=${MASTER_PORT:-$((28500 + RANDOM % 2000))}
DEEPSPEED=${DEEPSPEED:-deepspeed_zero2}
# PY_ARGS="${@:3}"
SLURM_GPUS_PER_TASK=${SLURM_GPUS_PER_TASK:-8}

# Print info
# echo "SLURM_GPUS_PER_TASK: $SLURM_GPUS_PER_TASK"
# echo SLURM_JOB_NUM_NODES
# echo SLURM_NODEID
PRIMARY_PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
echo "Primary node: $PRIMARY"
echo "Primary TCP port: $PRIMARY_PORT"
# echo "MASTER_ADDR: $MASTER_ADDR"
# echo "NODE_RANK: $NODE_RANK"
# echo "NNODES: $NNODES"

# Run with torchrun
PYTHONPATH="/blue/kgong/yxing2/Sa2VA-main"
echo $PYTHONPATH
# Launch with torch.distributed.launch

PT_LAUNCH_SCRIPT="/blue/kgong/yxing2/Sa2VA-main/tools/run_on_nodes.sh"
echo "Running \"$CONFIG\" on each node..."

srun --export=ALL --unbuffered "$PT_LAUNCH_SCRIPT" "$FILE" "$CONFIG" "$PYTHONPATH" "$SLURM_GPUS_PER_TASK"
