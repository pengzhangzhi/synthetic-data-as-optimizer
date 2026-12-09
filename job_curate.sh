#!/bin/bash
#SBATCH -J synopt
#SBATCH -p scavenger-h200
#SBATCH -A azhanglab_h200_s
#SBATCH --qos=azhanglab_h200
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH -o /work/zp70/synthetic_optimizer/logs/%x_%j.out
#SBATCH -e /work/zp70/synthetic_optimizer/logs/%x_%j.out
set -e
cd /work/zp70/synthetic_optimizer
/work/zp70/codd_bench/env/bin/python -u curate_runner.py "$1"
echo ALLDONE
