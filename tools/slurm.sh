#!/bin/bash
#SBATCH --job-name=vlm_training      # Job name\
#SBATCH --mail-type=END,FAIL         # Mail events (NONE, BEGIN, END, FAIL, ALL)\
#SBATCH --mail-user=yxing2@ufl.edu    # Where to send mail	\
#SBATCH --nodes=1                    # Run all processes on a single node	\
#SBATCH --ntasks=4                 # Run a single task		\
#SBATCH --cpus-per-task=8            # Number of CPU cores per task\
#SBATCH --mem=1024gb                    # Job memory request\
#SBATCH --time=20:00:00              # Time limit hrs:min:sec\
#SBATCH --output=parallel_%j.log     # Standard output and error log\
#SBATCH --partition=hpg-b200
#SBATCH --gpus=4

pwd; hostname; date

module load conda/24.7.1 cuda/12.8.1 gcc/12.2.0

cd /blue/kgong/yxing2/Sa2VA-main/

conda activate vlmb200

set -x

FILE=$1
CONFIG=$2
GPUS=${GPUS:-4}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
CPUS_PER_TASK=${CPUS_PER_TASK:-16}
MASTER_PORT=${MASTER_PORT:-$((28500 + $RANDOM % 2000))}
PARTITION=${PARTITION:-hpg-b200}
JOB_NAME=${JOB_NAME:-vlm_training}
QUOTATYPE=${QUOTATYPE:-auto}
SRUN_ARGS=${SRUN_ARGS:-""}
DEEPSPEED=${DEEPSPEED:-deepspeed_zero2}
MEM_PER_CPU=${MEM_PER_CPU:-1024}
PY_ARGS=${@:3}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
CUDA_HOME=${CONDA_PREFIX} \
LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$(realpath ~/.local/lib) \
MASTER_PORT=$MASTER_PORT \
srun -p ${PARTITION} \
  --job-name=${JOB_NAME} \
  --gres=gpu:${GPUS_PER_NODE} \
  --ntasks=${GPUS} \
  --mem-per-cpu=${MEM_PER_CPU} \
  --ntasks-per-node=${GPUS_PER_NODE} \
  --cpus-per-task=${CPUS_PER_TASK} \
  --kill-on-bad-exit=1 \
  python -u tools/${FILE}.py ${CONFIG} --launcher="slurm" --deepspeed $DEEPSPEED ${PY_ARGS}

date