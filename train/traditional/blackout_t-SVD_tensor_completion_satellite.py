# import numpy as np
# import torch
# from scipy.io import loadmat


# # -----------------------------
# # 
# # -----------------------------
# def load_3d_data_from_mat(mat_path):
#     mat = loadmat(mat_path)
#     for key, value in mat.items():
#         if key.startswith("__"):
#             continue
#         if isinstance(value, np.ndarray) and value.ndim == 3:
#             print(f"[INFO] Load variable '{key}' with shape {value.shape}")
#             return value
#     raise ValueError("No 3D array found in the .mat file.")


# # =========================================================
# # Whole Missing Sampling
# # =========================================================
# def whole_missing_data(slice_tensor, seed, missing_rate):
#     torch.manual_seed(seed)
#     rand_mat = torch.rand_like(slice_tensor)

#     mask_train = rand_mat > missing_rate   # True = 
#     mask_test = ~mask_train                # True = 
#     return mask_train, mask_test


# def apply_missing_data(slice_tensor, index):
#     out = slice_tensor.clone()
#     out[~index] = 0.0
#     return out


# def get_sample_whole(data, k, missing_rate, seed_num):
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#     slice_ = data[:, :, k].to("cpu").numpy()

#     # 
#     slice_[slice_ == 0.0] = float('nan')
#     slice_[np.isinf(slice_)] = float('nan')

#     slice_ = torch.from_numpy(slice_).to(device)

#     # 
#     index_train, index_test = whole_missing_data(
#         slice_, seed_num, missing_rate
#     )

#     # 
#     train_list = apply_missing_data(slice_, index_test)
#     test_list = apply_missing_data(slice_, index_train)

#     # 
#     idx_train = (train_list != 0) & (~torch.isnan(train_list))
#     coords_train = torch.stack(idx_train.nonzero(as_tuple=True), dim=1)

#     idx_test = (test_list != 0) & (~torch.isnan(test_list))
#     coords_test = torch.stack(idx_test.nonzero(as_tuple=True), dim=1)

#     train = [
#         (int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
#         for x in coords_train
#     ] if coords_train.numel() > 0 else []

#     test = [
#         (int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
#         for x in coords_test
#     ] if coords_test.numel() > 0 else []

#     return train, test





# # -----------------------------
# #  tensor  mask
# # -----------------------------
# def build_tensor_and_mask(shape, samples):
#     X = np.zeros(shape, dtype=float)
#     mask = np.zeros(shape, dtype=float)

#     for (i, j, k, v) in samples:
#         X[i, j, k] = v
#         mask[i, j, k] = 1.0

#     return X, mask


# # -----------------------------
# # t-SVD 
# # -----------------------------
# def t_svd_completion_iterative(X_missing, mask, rank=5, max_iter=50, tol=1e-4):

#     X_filled = X_missing.copy()

#     # 
#     mean_val = np.sum(X_filled * mask) / np.sum(mask)
#     X_filled[mask == 0] = mean_val

#     prev_filled = X_filled.copy()
#     I, J, K = X_filled.shape

#     for it in range(max_iter):

#         X_fft = np.fft.fft(X_filled, axis=2)

#         for k in range(K):
#             U, S, Vh = np.linalg.svd(X_fft[:, :, k], full_matrices=False)
#             S[rank:] = 0
#             X_fft[:, :, k] = (U * S) @ Vh

#         X_completed = np.fft.ifft(X_fft, axis=2).real
#         X_filled[mask == 0] = X_completed[mask == 0]

#         diff = np.linalg.norm(X_filled - prev_filled) / np.linalg.norm(prev_filled)

#         if diff < tol:
#             print(f"[INFO] Converged at iteration {it+1}, diff={diff:.6f}")
#             break

#         prev_filled = X_filled.copy()

#     return X_filled, X_completed


# # -----------------------------
# # 
# # -----------------------------
# def evaluate_metrics(X_completed, test_samples):

#     if len(test_samples) == 0:
#         return 0.0, 0.0, 0.0

#     sq_errors, abs_errors, gt_sq = [], [], []

#     for (i, j, k, v) in test_samples:
#         pred = X_completed[i, j, k]
#         sq_errors.append((pred - v) ** 2)
#         abs_errors.append(abs(pred - v))
#         gt_sq.append(v ** 2)

#     mse = np.mean(sq_errors)
#     mae = np.mean(abs_errors)
#     rse = np.sum(sq_errors) / (np.sum(gt_sq) + 1e-8)

#     return mse, mae, rse


# # -----------------------------
# # 
# # -----------------------------
# def main():

#     data_pth = "../data/Satellite/Satellite_part_3D.mat"

#     data_np = load_3d_data_from_mat(data_pth)
#     data = torch.from_numpy(data_np).float()

#     I, J, K = data.shape
#     print(f"[INFO] Data shape: {I} x {J} x {K}")

#     # 
#     k_slice = 0
#     missing_rate = 0.01
#     seed = 42

#     train_samples, test_samples = get_sample_whole(
#         data, k_slice, missing_rate, seed
#     )

#     print(f"Train samples: {len(train_samples)}")
#     print(f"Test samples : {len(test_samples)}")

#     #  tensor
#     X_missing, mask = build_tensor_and_mask(data.shape, train_samples)

#     # t-SVD 
#     X_filled, X_completed = t_svd_completion_iterative(
#         X_missing,
#         mask,
#         rank=5,
#         max_iter=50
#     )

#     # 
#     mse, mae, rse = evaluate_metrics(X_completed, test_samples)

#     print("===== Evaluation Metrics (t-SVD Iterative) =====")
#     print(f"MSE : {mse:.6f}")
#     print(f"MAE : {mae:.6f}")
#     print(f"RSE : {rse:.6f}")


# if __name__ == "__main__":
#     main()




import numpy as np
import torch
from scipy.io import loadmat


# -----------------------------
# 
# -----------------------------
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
# Whole Tensor Missing Sampling ⭐⭐⭐
# =========================================================
def get_sample_whole_tensor(data, missing_rate, seed):

    torch.manual_seed(seed)

    # 
    data = data.clone()
    data[torch.isinf(data)] = float('nan')

    # mask
    mask = torch.rand_like(data) > missing_rate

    # 
    valid = (~torch.isnan(data))

    train_mask = mask & valid
    test_mask = (~mask) & valid

    train_coords = train_mask.nonzero(as_tuple=True)
    test_coords = test_mask.nonzero(as_tuple=True)

    # 
    train = [
        (int(i), int(j), int(k), float(data[i, j, k]))
        for i, j, k in zip(*train_coords)
    ]

    test = [
        (int(i), int(j), int(k), float(data[i, j, k]))
        for i, j, k in zip(*test_coords)
    ]

    return train, test


# -----------------------------
#  tensor  mask
# -----------------------------
def build_tensor_and_mask(shape, samples):
    X = np.zeros(shape, dtype=float)
    mask = np.zeros(shape, dtype=float)

    for (i, j, k, v) in samples:
        X[i, j, k] = v
        mask[i, j, k] = 1.0

    return X, mask


# -----------------------------
# t-SVD 
# -----------------------------
def t_svd_completion_iterative(X_missing, mask, rank=5, max_iter=50, tol=1e-4):

    X_filled = X_missing.copy()

    mean_val = np.sum(X_filled * mask) / np.sum(mask)
    X_filled[mask == 0] = mean_val

    prev_filled = X_filled.copy()
    I, J, K = X_filled.shape

    for it in range(max_iter):

        X_fft = np.fft.fft(X_filled, axis=2)

        for k in range(K):
            U, S, Vh = np.linalg.svd(X_fft[:, :, k], full_matrices=False)
            S[rank:] = 0
            X_fft[:, :, k] = (U * S) @ Vh

        X_completed = np.fft.ifft(X_fft, axis=2).real
        X_filled[mask == 0] = X_completed[mask == 0]

        diff = np.linalg.norm(X_filled - prev_filled) / np.linalg.norm(prev_filled)

        if diff < tol:
            print(f"[INFO] Converged at iteration {it+1}, diff={diff:.6f}")
            break

        prev_filled = X_filled.copy()

    return X_filled, X_completed


# -----------------------------
# 
# -----------------------------
def evaluate_metrics(X_completed, test_samples):

    if len(test_samples) == 0:
        return 0.0, 0.0, 0.0

    sq_errors, abs_errors, gt_sq = [], [], []

    for (i, j, k, v) in test_samples:
        pred = X_completed[i, j, k]
        sq_errors.append((pred - v) ** 2)
        abs_errors.append(abs(pred - v))
        gt_sq.append(v ** 2)

    mse = np.mean(sq_errors)
    mae = np.mean(abs_errors)
    rse = np.sum(sq_errors) / (np.sum(gt_sq) + 1e-8)

    return mse, mae, rse


# -----------------------------
# 
# -----------------------------
def main():

    data_pth = "../data/Satellite/Satellite_part_3D.mat"

    data_np = load_3d_data_from_mat(data_pth)
    data = torch.from_numpy(data_np).float()

    I, J, K = data.shape
    print(f"[INFO] Data shape: {I} x {J} x {K}")

    # ⭐⭐⭐ Whole Tensor Missing
    missing_rate = 0.90
    seed = 42

    train_samples, test_samples = get_sample_whole_tensor(
        data,
        missing_rate,
        seed
    )

    print(f"Train samples: {len(train_samples)}")
    print(f"Test samples : {len(test_samples)}")

    #  tensor
    X_missing, mask = build_tensor_and_mask(data.shape, train_samples)

    # t-SVD 
    X_filled, X_completed = t_svd_completion_iterative(
        X_missing,
        mask,
        rank=5,
        max_iter=50
    )

    # 
    mse, mae, rse = evaluate_metrics(X_completed, test_samples)

    print("===== Evaluation Metrics (t-SVD Iterative) =====")
    print(f"MSE : {mse:.6f}")
    print(f"MAE : {mae:.6f}")
    print(f"RSE : {rse:.6f}")


if __name__ == "__main__":
    main()
