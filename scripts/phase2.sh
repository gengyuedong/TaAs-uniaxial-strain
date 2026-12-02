#!/bin/zsh
# Phase 2: band validation, Poisson relaxation, uniaxial-stress series. Waits for phase 1 to finish.
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
until grep -q POST_FINISHED runs/post.log; do sleep 30; done
$PY scripts/band_check.py runs/strain_+0.0 8
$PY scripts/poisson.py 8 0 1 -1 2 -2 3 -3 4 -4
for s in 1 -1 2 -2 3 -3 4 -4; do
  $PY scripts/run_case.py $s 8 stress && $PY scripts/post_case.py $s 8 stress || echo "STRESS $s FAILED"
done
echo PHASE2_FINISHED
