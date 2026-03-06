# # import numpy as np
# # import torch
# # from scipy.io import loadmat

# # # =========================================================
# # # 1.  .mat 
# # # =========================================================
# # def load_3d_data_from_mat(mat_path):
# #     mat = loadmat(mat_path)
# #     for key, value in mat.items():
# #         if key.startswith("__"):
# #             continue
# #         if isinstance(value, np.ndarray) and value.ndim == 3:
# #             print(f"[INFO] Load variable '{key}' with shape {value.shape}")
# #             return value
# #     raise ValueError("No 3D array found in the .mat file.")


# # # =========================================================
# # # 2. （ CP ）
# # # =========================================================
# # def get_sample(data, k, sample_rate, seed_num):
# #     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# #     slice_ = data[:, :, k].to("cpu").numpy()

# #     slice_[slice_ == 0.0] = float('nan')
# #     slice_[np.isinf(slice_)] = float('nan')
# #     slice_ = torch.from_numpy(slice_).to(device)

# #     i = int(sample_rate * 10)
# #     index_train, index_test = random_missing_data(slice_, seed_num, i)

# #     train_list = apply_missing_data(slice_, index_test)
# #     test_list = apply_missing_data(slice_, index_train)

# #     idx_train = (train_list != 0) & (~torch.isnan(train_list))
# #     coords_train = torch.stack(idx_train.nonzero(as_tuple=True), dim=1)

# #     idx_test = (test_list != 0) & (~torch.isnan(test_list))
# #     coords_test = torch.stack(idx_test.nonzero(as_tuple=True), dim=1)

# #     train = [(int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
# #              for x in coords_train] if coords_train.numel() > 0 else []

# #     test = [(int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
# #             for x in coords_test] if coords_test.numel() > 0 else []

# #     return train, test


# # def random_missing_data(slice_, seed, rate):
# #     torch.manual_seed(seed)
# #     mask = torch.rand_like(slice_) > (rate / 10.0)
# #     return mask, ~mask


# # def apply_missing_data(slice_, index):
# #     out = slice_.clone()
# #     out[~index] = 0.0
# #     return out


# # # =========================================================
# # # 3. t-SVD 
# # # =========================================================
# # def build_tensor_and_mask(shape, samples):
# #     X = np.zeros(shape, dtype=float)
# #     mask = np.zeros(shape, dtype=float)
# #     for (i, j, k, v) in samples:
# #         X[i, j, k] = v
# #         mask[i, j, k] = 1.0
# #     return X, mask


# # def t_svd_completion(X_missing, mask, rank):
# #     """
# #     X_missing: np.ndarray, shape (I,J,K)
# #     mask: np.ndarray, same shape, 1=observed,0=missing
# #     rank: int, truncation rank for t-SVD
# #     """
# #     I, J, K = X_missing.shape
# #     X_filled = X_missing.copy()

# #     # Step 1: 0
# #     X_filled[mask == 0] = 0.0

# #     # Step 2: FFT
# #     X_fft = np.fft.fft(X_filled, axis=2)

# #     # Step 3:  frontal slice  SVD 
# #     for k in range(K):
# #         U, S, Vh = np.linalg.svd(X_fft[:, :, k], full_matrices=False)
# #         S[rank:] = 0  # 
# #         X_fft[:, :, k] = (U * S) @ Vh

# #     # Step 4:  FFT
# #     X_completed = np.fft.ifft(X_fft, axis=2).real

# #     # Step 5: 
# #     X_filled[mask == 0] = X_completed[mask == 0]

# #     return X_filled, X_completed


# # # =========================================================
# # # 4. 
# # # =========================================================
# # def evaluate_metrics(X_completed, test_samples):
# #     if len(test_samples) == 0:
# #         return 0.0, 0.0, 0.0

# #     sq_errors, abs_errors, gt_sq = [], [], []
# #     for (i, j, k, v) in test_samples:
# #         pred = X_completed[i, j, k]
# #         sq_errors.append((pred - v) ** 2)
# #         abs_errors.append(abs(pred - v))
# #         gt_sq.append(v ** 2)

# #     mse = np.mean(sq_errors)
# #     mae = np.mean(abs_errors)
# #     rse = np.sum(sq_errors) / (np.sum(gt_sq) + 1e-8)
# #     return mse, mae, rse


# # # =========================================================
# # # 5. 
# # # =========================================================
# # def main():
# #     data_pth = "../data/Satellite/Satellite_part_3D.mat"
# #     data_np = load_3d_data_from_mat(data_pth)
# #     data = torch.from_numpy(data_np).float()
# #     I, J, K = data.shape
# #     print(f"[INFO] Data shape: {I} × {J} × {K}")

# #     # -----------------------------
# #     # 
# #     # -----------------------------
# #     k_slice = 0
# #     sample_rate = 0.7
# #     seed = 42

# #     train_samples, test_samples = get_sample(data, k_slice, sample_rate, seed)
# #     print(f"Train samples: {len(train_samples)}")
# #     print(f"Test samples : {len(test_samples)}")

# #     # -----------------------------
# #     #  tensor  mask
# #     # -----------------------------
# #     X_missing, mask = build_tensor_and_mask(data.shape, train_samples)

# #     # -----------------------------
# #     # t-SVD 
# #     # -----------------------------
# #     rank = 5  # t-SVD ，
# #     X_filled, X_completed = t_svd_completion(X_missing, mask, rank)

# #     # -----------------------------
# #     # 
# #     # -----------------------------
# #     mse, mae, rse = evaluate_metrics(X_completed, test_samples)
# #     print("===== Evaluation Metrics (t-SVD) =====")
# #     print(f"MSE : {mse:.6f}")
# #     print(f"MAE : {mae:.6f}")
# #     print(f"RSE : {rse:.6f}")


# # if __name__ == "__main__":
# #     main()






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

# # -----------------------------
# # 
# # -----------------------------
# def get_sample(data, k, sample_rate, seed_num):
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     slice_ = data[:, :, k].to("cpu").numpy()
#     slice_[slice_ == 0.0] = float('nan')
#     slice_[np.isinf(slice_)] = float('nan')
#     slice_ = torch.from_numpy(slice_).to(device)

#     i = int(sample_rate * 10)
#     index_train, index_test = random_missing_data(slice_, seed_num, i)
#     train_list = apply_missing_data(slice_, index_test)
#     test_list = apply_missing_data(slice_, index_train)

#     idx_train = (train_list != 0) & (~torch.isnan(train_list))
#     coords_train = torch.stack(idx_train.nonzero(as_tuple=True), dim=1)

#     idx_test = (test_list != 0) & (~torch.isnan(test_list))
#     coords_test = torch.stack(idx_test.nonzero(as_tuple=True), dim=1)

#     train = [(int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
#              for x in coords_train] if coords_train.numel() > 0 else []

#     test = [(int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
#             for x in coords_test] if coords_test.numel() > 0 else []

#     return train, test

# def random_missing_data(slice_, seed, rate):
#     torch.manual_seed(seed)
#     mask = torch.rand_like(slice_) > (rate / 10.0)
#     return mask, ~mask

# def apply_missing_data(slice_, index):
#     out = slice_.clone()
#     out[~index] = 0.0
#     return out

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

#     I, J, K = X_filled.shape
#     prev_filled = X_filled.copy()

#     for it in range(max_iter):
#         # FFT
#         X_fft = np.fft.fft(X_filled, axis=2)
#         # slice-wise SVD
#         for k in range(K):
#             U, S, Vh = np.linalg.svd(X_fft[:, :, k], full_matrices=False)
#             S[rank:] = 0
#             X_fft[:, :, k] = (U * S) @ Vh
#         # IFFT
#         X_completed = np.fft.ifft(X_fft, axis=2).real
#         # 
#         X_filled[mask == 0] = X_completed[mask == 0]

#         # 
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
#     for (i,j,k,v) in test_samples:
#         pred = X_completed[i,j,k]
#         sq_errors.append((pred - v)**2)
#         abs_errors.append(abs(pred - v))
#         gt_sq.append(v**2)
#     mse = np.mean(sq_errors)
#     mae = np.mean(abs_errors)
#     rse = np.sum(sq_errors)/(np.sum(gt_sq)+1e-8)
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
#     sample_rate = 0.7
#     seed = 42

#     train_samples, test_samples = get_sample(data, k_slice, sample_rate, seed)
#     print(f"Train samples: {len(train_samples)}, Test samples: {len(test_samples)}")

#     #  tensor  mask
#     X_missing, mask = build_tensor_and_mask(data.shape, train_samples)

#     # t-SVD 
#     rank = 5
#     max_iter = 50
#     X_filled, X_completed = t_svd_completion_iterative(X_missing, mask, rank, max_iter)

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

# -----------------------------
# 
# -----------------------------
def get_sample(data, k, missing_rate, seed_num):
    """
    data: torch.Tensor 
    k:  slice
    missing_rate: ，0~1
    seed_num: 
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    slice_ = data[:, :, k].to("cpu").numpy()
    slice_[slice_ == 0.0] = float('nan')
    slice_[np.isinf(slice_)] = float('nan')
    slice_ = torch.from_numpy(slice_).to(device)

    # 
    index_train, index_test = random_missing_data(slice_, seed_num, missing_rate)
    train_list = apply_missing_data(slice_, index_test)
    test_list = apply_missing_data(slice_, index_train)

    idx_train = (train_list != 0) & (~torch.isnan(train_list))
    coords_train = torch.stack(idx_train.nonzero(as_tuple=True), dim=1)

    idx_test = (test_list != 0) & (~torch.isnan(test_list))
    coords_test = torch.stack(idx_test.nonzero(as_tuple=True), dim=1)

    train = [(int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
             for x in coords_train] if coords_train.numel() > 0 else []

    test = [(int(x[0]), int(x[1]), k, float(data[x[0], x[1], k]))
            for x in coords_test] if coords_test.numel() > 0 else []

    return train, test

def random_missing_data(slice_, seed, missing_rate):
    """
    missing_rate: ，0~1
    ：
        mask_train: 
        mask_test: 
    """
    torch.manual_seed(seed)
    rand_mat = torch.rand_like(slice_)
    mask_train = rand_mat > missing_rate   # True = 
    mask_test = ~mask_train                # True = 
    return mask_train, mask_test

def apply_missing_data(slice_, index):
    out = slice_.clone()
    out[~index] = 0.0
    return out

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
    # 
    mean_val = np.sum(X_filled * mask) / np.sum(mask)
    X_filled[mask == 0] = mean_val

    I, J, K = X_filled.shape
    prev_filled = X_filled.copy()

    for it in range(max_iter):
        # FFT
        X_fft = np.fft.fft(X_filled, axis=2)
        # slice-wise SVD
        for k in range(K):
            U, S, Vh = np.linalg.svd(X_fft[:, :, k], full_matrices=False)
            S[rank:] = 0
            X_fft[:, :, k] = (U * S) @ Vh
        # IFFT
        X_completed = np.fft.ifft(X_fft, axis=2).real
        # 
        X_filled[mask == 0] = X_completed[mask == 0]

        # 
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
    for (i,j,k,v) in test_samples:
        pred = X_completed[i,j,k]
        sq_errors.append((pred - v)**2)
        abs_errors.append(abs(pred - v))
        gt_sq.append(v**2)
    mse = np.mean(sq_errors)
    mae = np.mean(abs_errors)
    rse = np.sum(sq_errors)/(np.sum(gt_sq)+1e-8)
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

    # -----------------------------
    # 
    # -----------------------------
    k_slice = 0
    missing_rate = 0.1   #  0~1
    seed = 42

    train_samples, test_samples = get_sample(data, k_slice, missing_rate, seed)
    print(f"Train samples: {len(train_samples)}, Test samples: {len(test_samples)}")

    #  tensor  mask
    X_missing, mask = build_tensor_and_mask(data.shape, train_samples)

    # t-SVD 
    rank = 5
    max_iter = 50
    X_filled, X_completed = t_svd_completion_iterative(X_missing, mask, rank, max_iter)

    # 
    mse, mae, rse = evaluate_metrics(X_completed, test_samples)
    print("===== Evaluation Metrics (t-SVD Iterative) =====")
    print(f"MSE : {mse:.6f}")
    print(f"MAE : {mae:.6f}")
    print(f"RSE : {rse:.6f}")

if __name__ == "__main__":
    main()
