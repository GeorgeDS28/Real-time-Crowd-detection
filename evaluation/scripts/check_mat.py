from pathlib import Path
from scipy.io import loadmat

mat_file = Path("evaluation/ground-truth/GT_IMG_1.mat")

data = loadmat(mat_file)

print(data.keys())

print("\n")

for key in data:
    if not key.startswith("__"):
        print(key)
        print(type(data[key]))
        print(data[key])