import numpy as np
import matplotlib.pyplot as plt

data = np.fromfile("data.bin", dtype=np.float32).reshape(-1, 2)
print(data)

plt.scatter(data[:, 0], data[:, 1], s=16)
plt.gca().set_aspect("equal")
plt.savefig('data.png')
