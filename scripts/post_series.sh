#!/bin/zsh
cd ~/Documents/Weyl-Semimetal/calculations
for s in "$@"; do
  d=runs/strain_$(printf '%+.1f' $s)
  while [ ! -f $d/TaAs_hr.dat ] || ! grep -q "All done" $d/TaAs.wout 2>/dev/null; do
    grep -q "CASE $s FAILED" runs/series.log && break
    sleep 20
  done
  [ -f $d/TaAs_hr.dat ] && ~/weyl-env/root/envs/weyl/bin/python scripts/post_case.py $s 3 || echo "POST $s SKIPPED"
done
echo POST_FINISHED
