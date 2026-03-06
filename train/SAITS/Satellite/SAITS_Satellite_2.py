# import os
# import pickle
# import random
# import datetime
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from tqdm import tqdm

# from model.SAITS_Satellite import SAITS_Satellite
# from dataset_Satellite import get_dataloader, get_dataloader_add_history
# from model.utils_for_train import set_seed, normalize_sum_to_one, window_slide, load_and_fill_data, find_nearest_neighbors
# from model.utils_CSDI import calc_quantile_CRPS, calc_quantile_CRPS_sum
# import scipy.io as scio

# # =======================
# # 
# # =======================
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# seed_value = 42
# set_seed(seed_value)

# batch_size = 16
# test_missing_ratio = 0.9
# nfold = 0
# nsample = 100
# hist_proportion = 0.0
# epochs = 5
# learning_rate = 1e-4
# window_size = 1
# stride = 1
# WX = 1
# Normal = True

# current_day = 2780
# num = 1

# data_name = 'Satellite_part_3D'
# data_file_path = '../data/Satellite/Satellite_part_3D.mat'
# data_preprocess_full_pth = '../data/data_preprocessing/Satellite_full.mat'
# data_preprocess_full_name = 'data'
# result_pth = '../result#/SAITS/Satellite/result.txt'

# foldername = "./save_SAITS_Satellite/"
# os.makedirs(foldername, exist_ok=True)

# # =======================
# # 
# # =======================
# def train():
#     # --------------------  --------------------
#     train_loader, test_loader, train_dataset = get_dataloader(
#         current_day=current_day,
#         num=num,
#         seed=seed_value,
#         nfold=nfold,
#         batch_size=batch_size,
#         missing_ratio=test_missing_ratio,
#         use_hist_cond=False,
#         dist_strategy="L2",
#         match_strategy="entire",
#         matching_times=0,
#         missing_type="random",
#     )
#     first_batch = next(iter(train_loader))
#     data_sample = first_batch["observed_data"].float()
#     K = data_sample.shape[1]   # num_features
#     L = data_sample.shape[2]   # time_steps

#     # --------------------  --------------------
#     model = SAITS_Satellite(
#         config={"model": {"num_features": K, "time_steps": L}},
#         device=device,
#     ).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=learning_rate)

#     # --------------------  --------------------
#     for epoch in range(epochs):
#         print(f"Epoch {epoch} X1")
#         model.train()
#         loss_sum_1 = 0

#         # --------- X1 ---------
#         with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:
#             for batch_no, batch in enumerate(it, start=1):
#                 batch["observed_data"] = batch["observed_data"].float().to(device)
#                 batch["observed_mask"] = batch["observed_mask"].float().to(device)
#                 optimizer.zero_grad()

#                 loss, _ = model(batch, missing_type="random", is_train=1)
#                 loss.backward()
#                 optimizer.step()
#                 loss_sum_1 += loss.item()
#                 it.set_postfix({"loss": loss.item()})

#         print(f"Epoch {epoch} X1 finished. Avg loss: {loss_sum_1/len(train_loader)}")

#         # --------- X2 ---------
#         print(f"Epoch {epoch} X2 (neighbor + history)")

#         # 
#         current_data = train_dataset.numpy() if isinstance(train_dataset, torch.Tensor) else np.array(train_dataset)
#         data_neigh = current_data.transpose(2, 1, 0)  # (features, time, samples)

#         # 
#         m2 = scio.loadmat(data_preprocess_full_pth)
#         matrix_past_fill = torch.tensor(m2[data_preprocess_full_name], dtype=torch.float32).to(device)
#         matrix_past_fill = matrix_past_fill.cpu().numpy()

#         m = scio.loadmat(data_file_path)
#         matrix_past = m[data_name]

#         # 
#         time_sample_matrix_fill = window_slide(matrix_past_fill, current_day, window_size, stride).astype(np.float32)
#         time_sample_matrix = window_slide(matrix_past, current_day, window_size, stride).astype(np.float32)

#         # 
#         neighbor_matrix, weight_neighbor, topk_idxs = find_nearest_neighbors(data_neigh, time_sample_matrix, time_sample_matrix_fill)
#         topk_idxs = topk_idxs * stride

#         # 
#         loss_sum_2_list = []
#         for n in range(neighbor_matrix.shape[0]):
#             neighbor_loader = get_dataloader_add_history(
#                 seed=seed_value,
#                 nfold=nfold,
#                 batch_size=batch_size,
#                 missing_ratio=test_missing_ratio,
#                 use_hist_cond=False,
#                 dist_strategy="L2",
#                 match_strategy="entire",
#                 matching_times=0,
#                 missing_type="random",
#                 neighbor_day=topk_idxs[n],
#                 num=num,
#             )

#             model.train()
#             loss_sum_2 = 0
#             with tqdm(neighbor_loader, mininterval=5.0, maxinterval=50.0) as it2:
#                 for batch_no2, batch2 in enumerate(it2, start=1):
#                     batch2["observed_data"] = batch2["observed_data"].float().to(device)
#                     batch2["observed_mask"] = batch2["observed_mask"].float().to(device)
#                     optimizer.zero_grad()

#                     loss, _ = model(batch2, missing_type="random", is_train=1)
#                     loss_sum_2 += loss
#             loss_sum_2_list.append(loss_sum_2)

#         # ---------  X1 + X2  ---------
#         W = [WX] + list(weight_neighbor) if Normal else [WX]*(1+len(weight_neighbor))
#         L = [loss_sum_1] + loss_sum_2_list

#         if Normal:
#             W = normalize_sum_to_one(W)

#         loss_total = 0
#         for i in range(len(W)):
#             loss_total += L[i] * W[i]

#         optimizer.zero_grad()
#         loss_total.backward()
#         optimizer.step()
#         print(f"Epoch {epoch} X2 finished. loss_total: {loss_total.item()}")

#         # =======================
#         # 
#         # =======================
#         model.eval()
#         mse_total = mae_total = er_total = rse_total = rmse_total = mape_total = mspe_total = 0
#         evalpoints_total = 0
#         all_target = []
#         all_observed_point = []
#         all_observed_time = []
#         all_evalpoint = []
#         all_generated_samples = []

#         with torch.no_grad():
#             for batch in test_loader:
#                 batch["observed_data"] = batch["observed_data"].float().to(device)
#                 batch["observed_mask"] = batch["observed_mask"].float().to(device)
#                 batch["gt_mask"] = batch["origin_mask"].float().to(device)

#                 output = model.evaluate(batch, hist_proportion=hist_proportion, nsample=nsample)

#                 samples, samples_final, c_target, eval_points, observed_points, observed_time = output
#                 samples = samples.permute(0,1,3,2)
#                 samples_final = samples_final.permute(0,2,1)
#                 c_target = c_target.permute(0,2,1)
#                 eval_points = eval_points.permute(0,2,1)
#                 observed_points = observed_points.permute(0,2,1)

#                 all_target.append(c_target)
#                 all_evalpoint.append(eval_points)
#                 all_observed_point.append(observed_points)
#                 all_observed_time.append(observed_time)
#                 all_generated_samples.append(samples)

#                 scaler = 1
#                 mean_scaler = 0

#                 mse_current = ((torch.abs((samples_final - c_target)) * eval_points) ** 2) * (scaler ** 2)
#                 mae_current = (torch.abs((samples_final - c_target) * eval_points)) * scaler
#                 er_current = torch.abs((samples_final - c_target)) * eval_points * scaler
#                 rmse_current = torch.sqrt(mse_current)
#                 c_target_safe = torch.where(c_target==0, torch.tensor(1e-8).to(device), c_target)
#                 rse_current = (torch.abs((samples_final - c_target_safe)**2) / (c_target_safe**2) * eval_points) * (scaler**2)
#                 mape_current = (torch.abs((samples_final - c_target_safe)/c_target_safe) * eval_points) * scaler * 100
#                 mspe_current = ((torch.abs((samples_final - c_target_safe)/c_target_safe)**2) * eval_points) * (scaler**2) * 100

#                 mse_total += mse_current.sum().item()
#                 mae_total += mae_current.sum().item()
#                 er_total += er_current.sum().item()
#                 rse_total += rse_current.sum().item()
#                 rmse_total += rmse_current.sum().item()
#                 mape_total += mape_current.sum().item()
#                 mspe_total += mspe_current.sum().item()
#                 evalpoints_total += eval_points.sum().item()

#             RMSE = rmse_total / evalpoints_total
#             MAE = mae_total / evalpoints_total
#             ER = er_total / evalpoints_total

#             print(f"Eval finished. RMSE={RMSE}, MAE={MAE}, ER={ER}")

#         # 
#         with open(foldername + f"/generated_outputs_epoch{epoch}.pk", "wb") as f:
#             all_target = torch.cat(all_target, dim=0)
#             all_evalpoint = torch.cat(all_evalpoint, dim=0)
#             all_observed_point = torch.cat(all_observed_point, dim=0)
#             all_observed_time = torch.cat(all_observed_time, dim=0)
#             all_generated_samples = torch.cat(all_generated_samples, dim=0)
#             pickle.dump([all_generated_samples, all_target, all_evalpoint, all_observed_point, all_observed_time, scaler, mean_scaler], f)

# if __name__ == "__main__":
#     train()
#     print("Training finished!")





import os
import pickle
import random
import datetime
import time  # ：time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from model.SAITS_our import SAITS_Satellite
from dataset_Satellite import get_dataloader, get_dataloader_add_history
from model.utils_for_train import set_seed, normalize_sum_to_one, window_slide, load_and_fill_data, find_nearest_neighbors
from model.utils_CSDI import calc_quantile_CRPS, calc_quantile_CRPS_sum
import scipy.io as scio

# =======================
# 
# =======================
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
seed_value = 42
set_seed(seed_value)

batch_size = 16
test_missing_ratio = 0.99
nfold = 0
nsample = 100
hist_proportion = 0.0
epochs = 500
learning_rate = 1e-4
window_size = 1
stride = 1
WX = 10
Normal = True

current_day = 2780
num = 1

data_name = 'Satellite_part_3D'
data_file_path = '../data/Satellite/Satellite_part_3D.mat'
data_preprocess_full_pth = '../data/data_preprocessing/Satellite_full.mat'
data_preprocess_full_name = 'data'
result_pth = '../result#/SAITS/Satellite/99%/result_2.txt'

# ：（）
result_dir = os.path.dirname(result_pth)
os.makedirs(result_dir, exist_ok=True)

foldername = "./save_SAITS_Satellite/"
os.makedirs(foldername, exist_ok=True)

# 
sample_rate = 1 - test_missing_ratio  #  = 1 - 
nc = None  # /
embedding_dim = None  # 

# =======================
# 
# =======================
def train():
    # --------------------  --------------------
    train_loader, test_loader, train_dataset = get_dataloader(
        current_day=current_day,
        num=num,
        seed=seed_value,
        nfold=nfold,
        batch_size=batch_size,
        missing_ratio=test_missing_ratio,
        use_hist_cond=False,
        dist_strategy="L2",
        match_strategy="entire",
        matching_times=0,
        missing_type="random",
        #missing_type="blackout"
    )
    first_batch = next(iter(train_loader))
    data_sample = first_batch["observed_data"].float()
    K = data_sample.shape[1]   # num_features
    L = data_sample.shape[2]   # time_steps

    # --------------------  --------------------
    model = SAITS_Satellite(
        config={"model": {"num_features": K, "time_steps": L}},
        device=device,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --------------------  --------------------
    for epoch in range(epochs):
        print(f"Epoch {epoch} X1")
        model.train()
        loss_sum_1 = 0

        # --------- X1 ---------
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch_no, batch in enumerate(it, start=1):
                batch["observed_data"] = batch["observed_data"].float().to(device)
                batch["observed_mask"] = batch["observed_mask"].float().to(device)
                optimizer.zero_grad()

                loss, _ = model(batch, missing_type="random", is_train=1)
                loss.backward()
                optimizer.step()
                loss_sum_1 += loss.item()
                it.set_postfix({"loss": loss.item()})

        avg_x1_loss = loss_sum_1 / len(train_loader)
        print(f"Epoch {epoch} X1 finished. Avg loss: {avg_x1_loss}")

        # --------- X2 ---------
        print(f"Epoch {epoch} X2 (neighbor + history)")

        # 
        current_data = train_dataset.numpy() if isinstance(train_dataset, torch.Tensor) else np.array(train_dataset)
        data_neigh = current_data.transpose(2, 1, 0)  # (features, time, samples)

        # 
        m2 = scio.loadmat(data_preprocess_full_pth)
        matrix_past_fill = torch.tensor(m2[data_preprocess_full_name], dtype=torch.float32).to(device)
        matrix_past_fill = matrix_past_fill.cpu().numpy()

        m = scio.loadmat(data_file_path)
        matrix_past = m[data_name]

        # 
        time_sample_matrix_fill = window_slide(matrix_past_fill, current_day, window_size, stride).astype(np.float32)
        time_sample_matrix = window_slide(matrix_past, current_day, window_size, stride).astype(np.float32)

        # 
        neighbor_matrix, weight_neighbor, topk_idxs = find_nearest_neighbors(data_neigh, time_sample_matrix, time_sample_matrix_fill)
        topk_idxs = topk_idxs * stride

        # 
        loss_sum_2_list = []
        for n in range(neighbor_matrix.shape[0]):
            neighbor_loader = get_dataloader_add_history(
                seed=seed_value,
                nfold=nfold,
                batch_size=batch_size,
                missing_ratio=test_missing_ratio,
                use_hist_cond=False,
                dist_strategy="L2",
                match_strategy="entire",
                matching_times=0,
                missing_type="random",
                #missing_type="blackout",
                neighbor_day=topk_idxs[n],
                num=num,
            )

            model.train()
            loss_sum_2 = 0
            with tqdm(neighbor_loader, mininterval=5.0, maxinterval=50.0) as it2:
                for batch_no2, batch2 in enumerate(it2, start=1):
                    batch2["observed_data"] = batch2["observed_data"].float().to(device)
                    batch2["observed_mask"] = batch2["observed_mask"].float().to(device)
                    optimizer.zero_grad()

                    loss, _ = model(batch2, missing_type="random", is_train=1)
                    loss_sum_2 += loss.item()  # ：.item()tensor
                    it2.set_postfix({"loss": loss.item()})
            loss_sum_2_list.append(loss_sum_2)

        # ---------  X1 + X2  ---------
        W = [WX] + list(weight_neighbor) if Normal else [WX]*(1+len(weight_neighbor))
        L = [loss_sum_1] + loss_sum_2_list

        if Normal:
            W = normalize_sum_to_one(W)

        loss_total = 0
        for i in range(len(W)):
            loss_total += L[i] * W[i]

        # ：loss_totaltensor（）
        if isinstance(loss_total, torch.Tensor):
            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()
        total_loss_val = loss_total.item() if isinstance(loss_total, torch.Tensor) else loss_total
        print(f"Epoch {epoch} X2 finished. loss_total: {total_loss_val}")

        # =======================
        # 
        # =======================
        model.eval()
        mse_total = mae_total = er_total = rse_total = rmse_total = mape_total = mspe_total = 0
        evalpoints_total = 0
        all_target = []
        all_observed_point = []
        all_observed_time = []
        all_evalpoint = []
        all_generated_samples = []

        # ：
        time_evaluate_start = time.time()

        with torch.no_grad():
            for batch in test_loader:
                batch["observed_data"] = batch["observed_data"].float().to(device)
                batch["observed_mask"] = batch["observed_mask"].float().to(device)
                batch["gt_mask"] = batch["origin_mask"].float().to(device)

                output = model.evaluate(batch, hist_proportion=hist_proportion, nsample=nsample)

                samples, samples_final, c_target, eval_points, observed_points, observed_time = output
                samples = samples.permute(0,1,3,2)
                samples_final = samples_final.permute(0,2,1)
                c_target = c_target.permute(0,2,1)
                eval_points = eval_points.permute(0,2,1)
                observed_points = observed_points.permute(0,2,1)

                all_target.append(c_target)
                all_evalpoint.append(eval_points)
                all_observed_point.append(observed_points)
                all_observed_time.append(observed_time)
                all_generated_samples.append(samples)

                scaler = 1
                mean_scaler = 0

                mse_current = ((torch.abs((samples_final - c_target)) * eval_points) ** 2) * (scaler ** 2)
                mae_current = (torch.abs((samples_final - c_target) * eval_points)) * scaler
                er_current = torch.abs((samples_final - c_target)) * eval_points * scaler
                rmse_current = torch.sqrt(mse_current)
                c_target_safe = torch.where(c_target==0, torch.tensor(1e-8).to(device), c_target)
                rse_current = (torch.abs((samples_final - c_target_safe)**2) / (c_target_safe**2) * eval_points) * (scaler**2)
                mape_current = (torch.abs((samples_final - c_target_safe)/c_target_safe) * eval_points) * scaler * 100
                mspe_current = ((torch.abs((samples_final - c_target_safe)/c_target_safe)**2) * eval_points) * (scaler**2) * 100

                mse_total += mse_current.sum().item()
                mae_total += mae_current.sum().item()
                er_total += er_current.sum().item()
                rse_total += rse_current.sum().item()
                rmse_total += rmse_current.sum().item()
                mape_total += mape_current.sum().item()
                mspe_total += mspe_current.sum().item()
                evalpoints_total += eval_points.sum().item()

            # 
            RMSE = rmse_total / evalpoints_total
            MAE = mae_total / evalpoints_total
            ER = er_total / evalpoints_total
            RSE = rse_total / evalpoints_total
            MSE = mse_total / evalpoints_total
            MAPE = mape_total / evalpoints_total
            MSPE = mspe_total / evalpoints_total

            print(f"Eval finished. RMSE={RMSE}, MAE={MAE}, ER={ER}")

            # =======================
            # ： result_pth
            # =======================
            try:
                with open(result_pth, 'a+', encoding='utf-8') as f:
                    # epoch，
                    f.write(f"\n{'='*50}\n")
                    f.write(f"Epoch {epoch} &\n")
                    f.write(f"{'='*50}\n")
                    # 
                    f.write("【】\n")
                    f.write(f"X1 : {avg_x1_loss:.6f}\n")
                    f.write(f"X2 : {total_loss_val:.6f}\n")
                    # 
                    f.write("\n【】\n")
                    f.write(f" (sample_rate): {sample_rate}\n")
                    f.write(f" (test_missing_ratio): {test_missing_ratio}\n")
                    f.write(f"nc: {nc}\n")
                    f.write(f" (embedding_dim): {embedding_dim}\n")
                    # 
                    f.write("\n【】\n")
                    f.write(f"test er: {ER:.6f}\n")
                    f.write(f"test_mae: {MAE:.6f}\n")
                    f.write(f"test_mse: {MSE:.6f}\n")
                    f.write(f"test_rse: {RSE:.6f}\n")
                    f.write(f"test_rmse: {RMSE:.6f}\n")
                    f.write(f"test_mape: {MAPE:.6f}\n")
                    f.write(f"test_mspe: {MSPE:.6f}\n")

                # 
                time_evaluate_end = time.time()
                time_evaluate = time_evaluate_end - time_evaluate_start
                with open(result_pth, 'a+', encoding='utf-8') as f:
                    f.write(f"\n【】\n")
                    f.write(f" X1 = {time_evaluate:.4f} \n")
                print(f"Epoch {epoch} : {result_pth}")

            except Exception as e:
                # ，
                print(f"⚠️ Epoch {epoch} ！: {e}")

        # 
        with open(foldername + f"/generated_outputs_epoch{epoch}.pk", "wb") as f:
            all_target = torch.cat(all_target, dim=0)
            all_evalpoint = torch.cat(all_evalpoint, dim=0)
            all_observed_point = torch.cat(all_observed_point, dim=0)
            all_observed_time = torch.cat(all_observed_time, dim=0)
            all_generated_samples = torch.cat(all_generated_samples, dim=0)
            pickle.dump([all_generated_samples, all_target, all_evalpoint, all_observed_point, all_observed_time, scaler, mean_scaler], f)

if __name__ == "__main__":
    train()
    print("\n！")
    print(f": {result_pth}")
