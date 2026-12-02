#!/bin/zsh
cd ~/Documents/Weyl-Semimetal/calculations
for s in "$@"; do
  ~/weyl-env/root/envs/weyl/bin/python scripts/run_case.py $s 8 || echo "CASE $s FAILED"
done
echo SERIES_FINISHED
