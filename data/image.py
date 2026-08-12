# /// script
# dependencies = [
#     "matplotlib",
#     "numpy",
# ]
# ///
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def visualize_spins(file_path="data/potts500.txt", output_image="data/potts_phase.png"):
    if not os.path.exists(file_path):
        # Fallback search if path relative to current dir
        if os.path.exists(os.path.basename(file_path)):
            file_path = os.path.basename(file_path)
        else:
            print(f"File {file_path} not found.")
            return

    print(f"Loading spin configuration from {file_path}...")
    spins = np.loadtxt(file_path)
    
    unique_vals = np.unique(spins)
    min_val, max_val = int(unique_vals.min()), int(unique_vals.max())
    
    plt.figure(figsize=(8, 8), dpi=150)
    
    if min_val < 0:
        # Ising model (-1 and +1)
        plt.imshow(spins, vmin=-1, vmax=1, cmap='gray', interpolation='nearest')
        plt.colorbar(ticks=[-1, 1], label='Ising Spin Direction (S_i)')
        plt.title(f"Ising Model Spin Phase (Grid: {spins.shape[0]}x{spins.shape[1]})", fontsize=14)
    else:
        # Potts model (0 to q-1)
        q = max_val + 1
        # Use discrete tab10/Set1 colormap for distinct Potts spin states
        try:
            cmap = plt.get_cmap('tab10', q) if q <= 10 else plt.get_cmap('viridis', q)
        except Exception:
            cmap = plt.cm.tab10 if q <= 10 else plt.cm.viridis
        im = plt.imshow(spins, vmin=0, vmax=q-1, cmap=cmap, interpolation='nearest')
        cbar = plt.colorbar(im, ticks=range(q), label=f'{q}-State Potts Spin Value (S_i)')
        cbar.ax.set_yticklabels([f'State {s}' for s in range(q)])
        plt.title(f"{q}-State Potts Model Phase Domains (Grid: {spins.shape[0]}x{spins.shape[1]})", fontsize=14)

    plt.axis('off')
    plt.tight_layout()
    
    plt.savefig(output_image, bbox_inches='tight')
    print(f"Phase diagram image saved to {output_image}")
    
    # Non-blocking show if running in GUI environment
    try:
        plt.show()
    except Exception:
        pass

if __name__ == '__main__':
    filename = sys.argv[1] if len(sys.argv) > 1 else "data/potts500.txt"
    out_img = sys.argv[2] if len(sys.argv) > 2 else "data/potts_phase.png"
    visualize_spins(filename, out_img)
