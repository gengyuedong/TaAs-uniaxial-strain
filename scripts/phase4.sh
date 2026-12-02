#!/bin/zsh
# Phase 4: robustness checks. (a) 8x8x8 Wannier mesh at 0 and -1 %; (b) PBE-relaxed lattice constants at 0, +-1 %.
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
until grep -q PHASE3_FINISHED runs/phase3.log; do sleep 30; done
for s in 0 -1 1; do
  NKW=8 $PY scripts/run_case.py $s 8 nk8 && $PY scripts/post_case.py $s 8 nk8 || echo "PHASE4 nk8 $s FAILED"
done
A0=$($PY -c "import json;print(json.load(open('runs_poisson/poisson.json'))['ref'][0])")
C0=$($PY -c "import json;print(json.load(open('runs_poisson/poisson.json'))['ref'][2])")
for s in 0 -1 1; do
  LATT_A=$A0 LATT_C=$C0 $PY scripts/run_case.py $s 8 pbe && $PY scripts/post_case.py $s 8 pbe || echo "PHASE4 pbe $s FAILED"
done
echo PHASE4_FINISHED
