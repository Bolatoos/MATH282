### MATH 282 ML Course Project
Compare 3 different ML algorithms.

### How to use github
git pull
git add .
git commit -m "help tips for update"
git push

### Setup environment
conda create -n 'name' python=3.11
conda install numpy pandas scikit-learn
conda activate 'name'

### Datasets
pip install ucimlrepo

### Experiments
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python demo_KRR.py
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python demo_Nystrom.py
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python demo_RFF.py
