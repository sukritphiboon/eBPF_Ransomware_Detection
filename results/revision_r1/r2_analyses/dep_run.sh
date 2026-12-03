#!/bin/bash
# usage: dep_run.sh <tag> <family...>
cd /root/overhead/replay
export PROJ_ROOT=/root/overhead/replay/proj
tag=$1; shift
for f in "$@"; do
  nice -n 10 venv/bin/python deployed_sim.py "$f" data benign proj/ML_Pipeline/logs/lofo_merged/ckpt benign_fp_list.json out dep_out >> logs/dep_$tag.log 2>&1
done
echo ALLDONE >> logs/dep_$tag.log
