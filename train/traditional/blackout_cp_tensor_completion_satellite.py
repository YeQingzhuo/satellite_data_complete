import numpy as np
import torch
import tensorly as tl
from tensorly.decomposition import parafac
from scipy.io import loadmat

tl.set_backend("numpy")


# =========================================================
# 1.  .mat 
# =========================================================
def load_3d_data_from_mat(mat_path):
    mat = loadmat(mat_path)

    for key, value in mat.items():
        if key.startswith("__"):
            continue
        if isinstance(value, np.ndarray) and value.ndim == 3:
            print(f"[INFO] Load variable '{key}' with shape {value.shape}")
            return value

    raise ValueError("No 3D array found in the .mat file.")


# =========================================================
# 2. Whole Missing 
# =========================================================
def whole_missing_data(slice_tensor, seed, missing_rate):
    """
    
    missing_rate:  0~1
    """
    torch.manual_seed(seed)

    rand_mat = torch.rand_like(slice_tensor)
    mask_train = rand_mat > missing_rate  # True=
    mask_test = ~mask_train               # True=

    return mask_train, mask_test


def apply_missing_data(slice_tensor, index):
    out = slice_tensor.clone()
    out[~index] = 0.0
    return out


def get_sample_whole(data, k, missing_rate, seed_num):
    """
     whole missing /
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    slice_ = data[:, :, k].to("cpu").numpy()

    # 
    slice_[slice_ == 0.0] = float("nan")
    slice_[np.isinf(slice_)] = float("nan")

    slice_ = torch.from_numpy(slice_).to(device)

    # 
    index_train, index_test = whole_missing_data(
        slice_, seed_num, missing_rate
    )

    # 
    train_list = apply_missing_data(slice_, index_test)
    test_list = apply_missing_data(slice_, index_train)

    # 
    idx_train = (train_list != 0) & (~torch.isnan(train_list))
    coords_train = torch.stack(idx_train.nonzero(as_tuple=True), dim=1)

    # 
    idx_test = (test_list != 0) & (~torch.isnan(test_list))
    coords_test = torch.stack(idx_test.nonzero(as_tuple=True), dim=1)

    # 
    train = [
        (int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
        for x in coords_train
    ] if coords_train.numel() > 0 else []

    test = [
        (int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
        for x in coords_test
    ] if coords_test.numel() > 0 else []

    return train, test


# =========================================================
# 3. CP 
# =========================================================
def build_tensor_and_mask(shape, samples):
    X = np.zeros(shape)
    mask = np.zeros(shape)

    for (i, j, k, v) in samples:
        X[i, j, k] = v
        mask[i, j, k] = 1.0

    return X, mask


def cp_tensor_completion(shape, samples, rank=5, n_iter_max=200):
    X_missing, mask = build_tensor_and_mask(shape, samples)

    cp_factors = parafac(
        X_missing,
        rank=rank,
        mask=mask,
        init="random",
        n_iter_max=n_iter_max,
        tol=1e-6,
        verbose=False
    )

    X_completed = tl.cp_to_tensor(cp_factors)

    X_filled = X_missing.copy()
    X_filled[mask == 0] = X_completed[mask == 0]

    return X_filled, X_completed


# =========================================================
# 4. 
# =========================================================
def evaluate_metrics(X_completed, test_samples):
    if len(test_samples) == 0:
        return 0.0, 0.0, 0.0

    sq, ab, gt = [], [], []

    for (i, j, k, v) in test_samples:
        pred = X_completed[i, j, k]
        sq.append((pred - v) ** 2)
        ab.append(abs(pred - v))
        gt.append(v ** 2)

    mse = np.mean(sq)
    mae = np.mean(ab)
    rse = np.sum(sq) / (np.sum(gt) + 1e-8)

    return mse, mae, rse


# =========================================================
# 5. 
# =========================================================
def main():

    data_pth = "../data/Satellite/Satellite_part_3D.mat"

    data_np = load_3d_data_from_mat(data_pth)
    data = torch.from_numpy(data_np).float()

    I, J, K = data.shape
    print(f"[INFO] Shape: {I} x {J} x {K}")

    # 
    k_slice = 0
    missing_rate = 0.1
    seed = 42

    train_samples, test_samples = get_sample_whole(
        data, k_slice, missing_rate, seed
    )

    print("Train:", len(train_samples))
    print("Test :", len(test_samples))

    X_filled, X_completed = cp_tensor_completion(
        (I, J, K),
        train_samples,
        rank=6
    )

    mse, mae, rse = evaluate_metrics(X_completed, test_samples)

    print("\n===== Metrics =====")
    print("MSE:", mse)
    print("MAE:", mae)
    print("RSE:", rse)


if __name__ == "__main__":
    main()
