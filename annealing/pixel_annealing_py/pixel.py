from PIL import Image
import numpy as np
from numba import njit

# ----------------------------
# Helper Functions
# ----------------------------

@njit
def compute_energy(current, target):
    """Energy = sum of absolute differences with target image."""
    return np.sum(np.abs(current.astype(np.int32) - target.astype(np.int32)))

@njit
def anneal(current, target, T_init=5000.0, T_final=0.1, max_iter=5_000_000):
    h, w, _ = current.shape
    T = T_init

    for i in range(max_iter):
        # Pick a random pixel
        x1 = np.random.randint(0, w)
        y1 = np.random.randint(0, h)

        # Pick a random neighbor
        neighbors = []
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = x1 + dx, y1 + dy
            if 0 <= nx < w and 0 <= ny < h:
                neighbors.append((nx, ny))
        if not neighbors:
            continue
        idx = np.random.randint(0, len(neighbors))
        x2, y2 = neighbors[idx]

        # Energy before swap
        val1, val2 = current[y1, x1].copy(), current[y2, x2].copy()
        energy_before = (np.sum(np.abs(val1.astype(np.int32) - target[y1, x1].astype(np.int32))) +
                         np.sum(np.abs(val2.astype(np.int32) - target[y2, x2].astype(np.int32))))

        # Swap
        current[y1, x1], current[y2, x2] = val2, val1

        # Energy after swap
        energy_after = (np.sum(np.abs(current[y1, x1].astype(np.int32) - target[y1, x1].astype(np.int32))) +
                        np.sum(np.abs(current[y2, x2].astype(np.int32) - target[y2, x2].astype(np.int32))))

        delta = energy_after - energy_before

        # Accept or reject
        if delta > 0 and np.random.random() >= np.exp(-delta / T):
            # Revert swap
            current[y1, x1], current[y2, x2] = val1, val2

        # Cooling schedule: linear or exponential
        T = T_final + (T_init - T_final) * (1 - i / max_iter)

    return current

# ----------------------------
# Main
# ----------------------------

# Load target image
target_img = Image.open("target.png").convert("RGB")
target = np.array(target_img, dtype=np.uint8)
h, w, _ = target.shape

# Create random start image
start_pixels = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
Image.fromarray(start_pixels).save("start.png")

# Run annealing
output_pixels = anneal(start_pixels, target, T_init=2.0, T_final=0.1, max_iter=50_000_000)

# Save output
Image.fromarray(output_pixels).save("output.png")
