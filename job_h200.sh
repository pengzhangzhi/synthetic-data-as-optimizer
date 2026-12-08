#!/bin/bash
#SBATCH -J synopt
#SBATCH -p scavenger-h200
#SBATCH -A azhanglab_h200_s
#SBATCH --qos=azhanglab_h200
#SBATCH --gres=gpu:h200:2
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /work/zp70/synthetic_optimizer/logs/%x_%j.out
#SBATCH -e /work/zp70/synthetic_optimizer/logs/%x_%j.out
set -e
ROOT=/work/zp70/synthetic_optimizer
# snapshot the code so that edits to the working tree cannot change a running job
SNAP=$ROOT/logs/code_$SLURM_JOB_ID
mkdir -p $SNAP && cp $ROOT/*.py $SNAP/ && cd $SNAP
mkdir -p $SNAP/results && ln -sfn $ROOT/results/_teacher_cache $SNAP/results/_teacher_cache 2>/dev/null || true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/work/zp70/codd_bench/env/bin/python
echo "host=$(hostname) gpus=$CUDA_VISIBLE_DEVICES cfg=$1 workers=${2:-24} snap=$SNAP"
$PY runner.py "$ROOT/$1" "${2:-24}"
echo "ALLDONE $1"
