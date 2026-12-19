export PATH=$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
python -u independent.py car bus truck motorcycle > metrics/hold_vehicles.txt 2>&1 &
python -u independent.py excavator concrete_mixer jackhammer > metrics/hold_construction.txt 2>&1 &
python -u independent.py compressor pile_driver circular_saw > metrics/hold_tools.txt 2>&1 &
python -u check_replay.py 0004_drone > metrics/hold_R012.log 2>&1 &
wait
