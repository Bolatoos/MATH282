### MATH 282 · Machine Learning Course Project

This project compares three kernel regression methods: Kernel Ridge Regression (KRR), the Nyström approximation, and Random Fourier Features (RFF).

**Environment setup**

Create and activate the Conda environment, then install the dependencies.

```bash
conda create -n math282 python=3.11
conda activate math282
conda install numpy pandas scikit-learn
pip install ucimlrepo
```

**Run the experiments**

```bash
# Kernel Ridge Regression
python demo_KRR.py

# Nyström approximation
python demo_Nystrom.py

# Random Fourier Features
python demo_RFF.py
```

**Git workflow**

Pull the latest changes before you start working.

```bash
git pull
```

After making your changes, review them and replace the example commit message with a short description of your update.

```bash
git status
git add .
git commit -m "Update experiment instructions"
git push
```
