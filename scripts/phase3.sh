#!/bin/zsh
# Phase 3: symmetry-decomposition checks (biaxial, c-axis) and a fine uniaxial grid near zero.
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
until grep -q PHASE2_FINISHED runs/phase2.log; do sleep 30; done
for job in "1 biax" "-1 biax" "1 caxis" "-1 caxis" "0.5 strain" "-0.5 strain" "1.5 strain" "-1.5 strain"; do
  s=${job% *}; k=${job#* }
  $PY scripts/run_case.py $s 8 $k && $PY scripts/post_case.py $s 8 $k || echo "PHASE3 $job FAILED"
done
echo PHASE3_FINISHED
