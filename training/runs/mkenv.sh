source ~/Desktop/R/miniconda3/etc/profile.d/conda.sh
conda env remove -y -n drone >/dev/null 2>&1
rm -rf ~/Desktop/R/miniconda3/envs/drone
conda create -y -n drone --clone emotion --offline
~/Desktop/R/miniconda3/envs/drone/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())" && echo ENV_DONE
