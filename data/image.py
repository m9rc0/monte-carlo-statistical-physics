# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "matplotlib>=3.11.1",
#     "numpy>=2.5.1",
# ]
# ///
import numpy as np
import matplotlib.pyplot as plt

spins = np.loadtxt('ising1000.txt')

plt.imshow(spins, vmin = -1, vmax = 1, cmap = 'gray')

plt.show()
