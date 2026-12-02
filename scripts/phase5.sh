#!/bin/zsh
# Phase 5: the thesis's large strains (replication only; unphysical).
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
until grep -q PHASE4_FINISHED runs/phase4.log; do sleep 30; done
for s in -5 10 -10 20 -20 30; do
  $PY scripts/run_case.py $s 8 && $PY scripts/post_case.py $s 8 || echo "PHASE5 $s FAILED"
done
echo PHASE5_FINISHED
