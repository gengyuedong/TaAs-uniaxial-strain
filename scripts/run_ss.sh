#!/bin/zsh
cd ~/Documents/Weyl-Semimetal/calculations
export PATH=~/weyl-env/root/envs/weyl/bin:$PATH OMP_NUM_THREADS=1
for s in +0.0 -2.0 +2.0; do
  d=runs/nk8_$s
  python3 scripts/make_wt.py $d ss
  (cd $d/wt_ss && mpirun -np 2 ~/weyl-env/wannier_tools/bin/wt.x > wt.log 2>&1)
  echo "ss $s done: $(grep 'Time cost for SlabSS' $d/wt_ss/WT.out)"
done
echo SS_FINISHED
