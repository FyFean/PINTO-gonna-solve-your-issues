import numpy as np
import tensorflow as tf
import os

def make_gaussian_ic(H=32, W=32):
    """
    Create a single Gaussian blob initial condition (H, W, 1)
    """
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)
    xx, yy = np.meshgrid(x, y, indexing="xy")

    # Random Gaussian parameters
    mux = np.random.uniform(0.2, 0.8)
    muy = np.random.uniform(0.2, 0.8)
    sigma = np.random.uniform(0.5, 0.15)

    gaussian = np.exp(-((xx-mux)**2 + (yy-muy)**2) / (2*sigma**2))
    gaussian = gaussian[..., None]  # (H, W, 1)
    return gaussian.astype("float32")


def generate_small_dataset(batch_size=5, H=32, W=32, T=10):
    """
    Create a dummy mini dataset for PINTOTrainer.
    Output batch matches trainer expectations:
      - query_coords: (B, Nq, 3)
      - ic_coords:    (B, Nic, 3)
      - ic_values:    (B, Nic, 1)
      - bc_coords:    (B, Nb, 3)
    """
    # Space grid
    xs = np.linspace(0, 1, W)
    ys = np.linspace(0, 1, H)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    # --- Initial condition coords at t=0 ---
    ic_coords = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)  # (H,W,3)
    ic_coords = ic_coords.reshape(-1, 3)  # (1024,3)

    # --- Query coords for all time steps ---
    ts = np.linspace(0, 0.1, T)
    query_list = []
    for t in ts:
        tt = np.full_like(xx, t)
        coords_t = np.stack([xx, yy, tt], axis=-1)  # (H,W,3)
        query_list.append(coords_t.reshape(-1, 3))
    query_coords = np.concatenate(query_list, axis=0)  # (T*H*W,3)

    # --- Boundary coords: x==0 or x==1 or y==0 or y==1 ---
    bmask = np.logical_or.reduce((
        np.isclose(xx, 0), np.isclose(xx, 1),
        np.isclose(yy, 0), np.isclose(yy, 1),
    ))
    bc_coords = np.stack([xx[bmask], yy[bmask], np.zeros(np.sum(bmask))], axis=-1)

    # --- Batch repeat ---
    batch_ic_coords = np.repeat(ic_coords[None, ...], batch_size, axis=0)
    batch_query_coords = np.repeat(query_coords[None, ...], batch_size, axis=0)
    batch_bc_coords = np.repeat(bc_coords[None, ...], batch_size, axis=0)

    # Create IC values for each sample
    batch_ic_values = np.zeros((batch_size, ic_coords.shape[0], 1), dtype="float32")
    for b in range(batch_size):
        ic = make_gaussian_ic(H, W)  # (H,W,1)
        batch_ic_values[b] = ic.reshape(-1, 1)

    batch = {
        "ic_coords": batch_ic_coords.astype("float32"),
        "ic_values": batch_ic_values.astype("float32"),
        "query_coords": batch_query_coords.astype("float32"),
        "bc_coords": batch_bc_coords.astype("float32"),
    }

    return batch



import numpy as np

def split_pinto_dataset(
        batch_np,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        save_path=None,
        seed=None
    ):
    """
    Splits dataset (dict of np arrays) into train/val/test sets.
    Splits on the batch dimension (axis=0), which is correct for PINTO data.

    Returns
    -------
    train_set, val_set, test_set : dicts with same keys as input
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    B = batch_np["ic_coords"].shape[0]

    # Generate shuffled indices so splitting is random
    idx = np.arange(B)
    np.random.shuffle(idx)

    # Compute splits
    n_train = int(train_ratio * B)
    n_val   = int(val_ratio   * B)
    n_test  = B - n_train - n_val

    idx_train = idx[:n_train]
    idx_val   = idx[n_train:n_train+n_val]
    idx_test  = idx[n_train+n_val:]

    def extract_subset(indices):
        subset = {}
        for k, v in batch_np.items():
            subset[k] = v[indices]
        return subset

    train_set = extract_subset(idx_train)
    val_set   = extract_subset(idx_val)
    test_set  = extract_subset(idx_test)


    split_info = {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
    }

    # ---- save split info if path given ----
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, **split_info)
        print(f"📁 Saved dataset split indices to: {save_path}")



    return train_set, val_set, test_set



# Example usage
if __name__ == "__main__":
    batch = generate_small_dataset()
    for k, v in batch.items():
        print(k, v.shape)
