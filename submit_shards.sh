#!/bin/bash
# Shard a config JSONL across many GPU jobs on whatever partitions are free.
# Usage: submit_shards.sh <config.jsonl> [nshards]
set -e
CFG=$1; N=${2:-6}
ROOT=/work/zp70/synthetic_optimizer
BASE=$(basename "$CFG" .jsonl)
mkdir -p $ROOT/configs/shards
/work/zp70/codd_bench/env/bin/python - "$CFG" "$N" "$BASE" <<'PY'
import json, sys, os
cfg, n, base = sys.argv[1], int(sys.argv[2]), sys.argv[3]
lines = open(cfg).read().splitlines()
# round-robin so every shard gets a mix of cheap and expensive runs
sh = [[] for _ in range(n)]
for i, l in enumerate(lines):
    sh[i % n].append(l)
for i, s in enumerate(sh):
    p = f"/work/zp70/synthetic_optimizer/configs/shards/{base}_{i}.jsonl"
    open(p, "w").write("\n".join(s) + "\n")
    print(p, len(s))
PY

# (partition, account, qos, gres, cpus) tiers, best first
# NOTE: job_h200.sh carries "#SBATCH --qos=azhanglab_h200", which is only valid
# on the H200 partitions, so every other tier must override it with normal.
TIERS=(
  "scavenger-h200|azhanglab_h200_s|azhanglab_h200|gpu:h200:2|16"
  "scavenger-h200|azhanglab_h200_s|azhanglab_h200|gpu:h200:2|16"
  "cellbio-dgx-low|chatterjee|normal|gpu:nvidia_a100-sxm4-80gb:4|32"
  "scavenger-gpu|chatterjee|normal|gpu:6000_ada:2|16"
  "scavenger-gpu|chatterjee|normal|gpu:a5000:2|16"
  "scavenger-gpu|chatterjee|normal|gpu:a6000:2|16"
  "scavenger-gpu|tonglab|normal|gpu:5000_ada:2|16"
  "scavenger-gpu|tonglab|normal|gpu:2080:4|16"
)
for i in $(seq 0 $((N-1))); do
  T=${TIERS[$((i % ${#TIERS[@]}))]}
  IFS='|' read -r P A Q G C <<< "$T"
  ARGS="-p $P -A $A --gres=$G -c $C --qos=$Q"
  [ "$P" != "cellbio-dgx-low" ] && ARGS="$ARGS --requeue"
  echo -n "shard $i -> $P ($G): "
  sbatch $ARGS $ROOT/job_h200.sh configs/shards/${BASE}_${i}.jsonl $C 2>&1 | tail -1
done
