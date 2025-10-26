#!/bin/bash

# Script to launch a torch.distributed training run on a single node of
# a multi-node training.
#
# Modify `LAUNCH_CMD` to launch with/without torch.distributed.launch.
#
# PRIMARY (the primary node hostname) and PRIMARY_PORT (the TCP port
# used to establish communication with the primary node) are provided as
# environment variables by `init_node_info` called in `launch.sh`.
#
# (c) 2021, Brian J. Stucky, UF Research Computing
# 2021/09, modified by Huiwen Ju, hju@nvidia.com
module load conda/24.7.1 cuda/12.8.1 gcc/12.2.0

conda activate vlmb200

FILE=$1
CONFIG=$2
PYTHONPATH=$3
SLURM_GPUS_PER_TASK=$4
DEEPSPEED=${DEEPSPEED:-deepspeed_zero2}

echo "Starting on $(hostname) with node_rank=$SLURM_PROCID" >&2

export PYTHONPATH="/blue/kgong/yxing2/Sa2VA-main:$PYTHONPATH"

PORT=${PORT:-$((28500 + $RANDOM % 2000))}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

# This should be the complete command to launch the per-node training run.
# Launch with torch.distributed.launch
# LAUNCH_CMD="$PYTHON_PATH \
#         -m torch.distributed.launch \
#               --nproc_per_node=$SLURM_GPUS_PER_TASK \
#               --nnodes=$SLURM_JOB_NUM_NODES \
#               --node_rank=$SLURM_NODEID \
#               --master_addr=$PRIMARY \
#               --master_port=$PRIMARY_PORT \
#             $TRAINING_CMD"
LAUNCH_CMD="python -m torch.distributed.launch --nproc_per_node=$SLURM_GPUS_PER_TASK \
               --nnodes=$SLURM_JOB_NUM_NODES \
               --node_rank=$SLURM_NODEID \
               --master_addr=$MASTER_ADDR \
               --master_port=$PORT \
          tools/${FILE}.py ${CONFIG} --launcher pytorch --deepspeed $DEEPSPEED"
echo $LAUNCH_CMD
source "/home/yxing2/pt_multinode_helper_funcs.sh"
run_with_retry "$LAUNCH_CMD"