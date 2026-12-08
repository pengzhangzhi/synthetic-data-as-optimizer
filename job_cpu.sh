#!/bin/bash
#SBATCH -J synopt_cpu
#SBATCH -p common
#SBATCH -A tonglab
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o /work/zp70/synthetic_optimizer/logs/%x_%j.out
set -e
cd /work/zp70/synthetic_optimizer
PY=/work/zp70/codd_bench/env/bin/python
export OMP_NUM_THREADS=8
echo "host=$(hostname) cmd=$@"
$PY -u "$@"
echo ALLDONE
