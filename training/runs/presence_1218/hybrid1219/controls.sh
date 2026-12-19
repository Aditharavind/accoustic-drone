export PATH=$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
python -u interference.py car bus truck motorcycle > metrics/vehicles.txt 2>&1 &
python -u interference.py excavator concrete_mixer jackhammer > metrics/construction.txt 2>&1 &
python -u interference.py compressor pile_driver circular_saw > metrics/tools.txt 2>&1 &
python -u check_replay.py R012 > metrics/R012.log 2>&1 &
wait
