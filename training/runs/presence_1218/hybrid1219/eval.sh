#!/bin/bash
export PATH=$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
python -I -B -u presence_worker.py ../release hover-fast 7 > demo.log 2>demo.err &
for f in R001b R004 R008 R009 R010 0001_ 0004_bg 0004_drone; do
    python -u check_replay.py "$f" > metrics/"$f".log 2>&1 &
done
wait
