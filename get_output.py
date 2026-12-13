import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def bin_stems(directory="."):
    return sorted(p.stem for p in Path(directory).glob("*.bin") if p.is_file())

files = bin_stems()

for file in files:
    data = np.fromfile(f"{file}.bin", dtype=np.float32).reshape(-1, 2)

    if file == 'data010':
        print(data)

    plt.scatter(data[:, 0], data[:, 1], s=16)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.gca().set_aspect("equal")
    plt.savefig(f"{file}.png")
    plt.close()
