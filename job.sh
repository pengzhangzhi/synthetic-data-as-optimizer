#!/bin/bash
#SBATCH -J synopt
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:4
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 10:00:00
#SBATCH -o /work/zp70/synthetic_optimizer/logs/%x_%j.out
#SBATCH -e /work/zp70/synthetic_optimizer/logs/%x_%j.out
set -e
cd /work/zp70/synthetic_optimizer
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/work/zp70/codd_bench/env/bin/python
echo "host=$(hostname) gpus=$CUDA_VISIBLE_DEVICES cfg=$1 workers=${2:-24}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY runner.py "$1" "${2:-24}"
echo "ALLDONE $1"
