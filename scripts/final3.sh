#!/bin/zsh
cd ~/Documents/Weyl-Semimetal/calculations
PY=~/weyl-env/root/envs/weyl/bin/python
export NKW=8
until grep -q FINAL_FINISHED runs/final2.log; do sleep 30; done
rm -rf runs/biax8_* runs/caxis8_*
for s in 1 -1; do
  REUSE_FROM=biax $PY scripts/run_case.py $s 8 biax8 && $PY scripts/post_case.py $s 8 biax8 || echo "biax8 $s FAILED"
  REUSE_FROM=caxis $PY scripts/run_case.py $s 8 caxis8 && $PY scripts/post_case.py $s 8 caxis8 || echo "caxis8 $s FAILED"
done
echo FINAL3_FINISHED
