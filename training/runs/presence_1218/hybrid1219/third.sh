export PATH=$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
python -u final_interference.py car bus truck motorcycle > final_controls/vehicles.txt 2>&1 &
python -u final_interference.py excavator concrete_mixer jackhammer > final_controls/construction.txt 2>&1 &
python -u final_interference.py compressor pile_driver circular_saw > final_controls/tools.txt 2>&1 &
python -u check_replay.py 0004_bg > final_controls/R012.log 2>&1 &
wait
