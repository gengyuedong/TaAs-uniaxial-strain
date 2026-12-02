#!/bin/zsh
# Production on the 8x8x8 Wannier mesh, then relaxation variants, then replication of very large strains.
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
export NKW=8
echo "== nk8 clamped"
for s in -0.5 0.5 -3 3 -1.5 1.5 -4 4; do
  REUSE_FROM=strain $PY scripts/run_case.py $s 8 nk8 && $PY scripts/post_case.py $s 8 nk8 || echo "nk8 $s FAILED"
done
echo NK8_FINISHED
echo "== biax / caxis on nk8"
for s in 1 -1; do
  REUSE_FROM=biax $PY scripts/run_case.py $s 8 biax8 && $PY scripts/post_case.py $s 8 biax8 || echo "biax8 $s FAILED"
  REUSE_FROM=caxis $PY scripts/run_case.py $s 8 caxis8 && $PY scripts/post_case.py $s 8 caxis8 || echo "caxis8 $s FAILED"
done
echo "== poisson"; NKW=6 $PY scripts/poisson.py 8 0 1 -1 2 -2
for s in 1 -1 2 -2; do
  $PY scripts/run_case.py $s 8 stress && $PY scripts/post_case.py $s 8 stress || echo "STRESS $s FAILED"
done
echo "== pbe lattice"
A0=$($PY -c "import json;print(json.load(open('runs_poisson/poisson.json'))['ref'][0])")
C0=$($PY -c "import json;print(json.load(open('runs_poisson/poisson.json'))['ref'][2])")
for s in 0 -1 1; do
  LATT_A=$A0 LATT_C=$C0 $PY scripts/run_case.py $s 8 pbe && $PY scripts/post_case.py $s 8 pbe || echo "pbe $s FAILED"
done
echo "== big strains (6x6x6 mesh, replication only)"
export NKW=6
for s in 10 -10 30 -20; do
  $PY scripts/run_case.py $s 8 && $PY scripts/post_case.py $s 8 || echo "BIG $s FAILED"
done
echo FINAL_FINISHED
