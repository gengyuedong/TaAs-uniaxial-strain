#!/bin/zsh
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
until grep -q PHASE3_FINISHED runs/phase3.log; do sleep 30; done
echo "== dft ring lines"; $PY scripts/dft_rings.py strain 8 0 -1 1 -2 2 -0.5 0.5 -3 3 -4 4 -1.5 1.5
echo "== nk8"
for s in 0 -1 1 -2 2; do
  NKW=8 $PY scripts/run_case.py $s 8 nk8 && $PY scripts/post_case.py $s 8 nk8 || echo "nk8 $s FAILED"
done
echo "== poisson"; $PY scripts/poisson.py 8 0 1 -1 2 -2 3 -3
for s in 1 -1 2 -2 3 -3; do
  $PY scripts/run_case.py $s 8 stress && $PY scripts/post_case.py $s 8 stress || echo "STRESS $s FAILED"
done
echo "== pbe lattice"
A0=$($PY -c "import json;print(json.load(open('runs_poisson/poisson.json'))['ref'][0])")
C0=$($PY -c "import json;print(json.load(open('runs_poisson/poisson.json'))['ref'][2])")
for s in 0 -1 1; do
  LATT_A=$A0 LATT_C=$C0 $PY scripts/run_case.py $s 8 pbe && $PY scripts/post_case.py $s 8 pbe || echo "pbe $s FAILED"
done
echo "== big strains"
for s in -5 10 -10 20 -20 30; do
  $PY scripts/run_case.py $s 8 && $PY scripts/post_case.py $s 8 || echo "BIG $s FAILED"
done
echo REST_FINISHED
