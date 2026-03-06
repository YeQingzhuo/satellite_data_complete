import os
import pickle
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import scipy.io as scio

# =======================
# （）
# =======================
from model.utils_for_train import set_seed
from dataset_Satellite import get_dataloader  # SAITS
from model.TimesNet import Model
from utils.metrics import metric

# =======================
# （SAITS，）
# =======================
# 
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
seed_value = 42
set_seed(seed_value)

# （SAITS）
batch_size = 16
test_missing_ratio = 0.99  # （SAITS）
epochs = 2000
learning_rate = 1e-4
window_size = 1
stride = 1

# （SAITS，batch）
nfold = 0
nsample = 100
hist_proportion = 0.0
current_day = 2776
num = 5

# （=1-，SAITS）
sample_rate = 1 - test_missing_ratio
nc = None  # /，
embedding_dim = 128  # ，K（K2-4）

# （，SAITS，）
data_name = 'Satellite_part_3D'
# result_pth = '../result/TimesNet/Satellite/random/90%/result_day5.txt'
result_pth = '../result/TimesNet/Satellite/blankout/99%/result_day5.txt'
save_dir_path = "./save_TimesNet_Satellite/"

# （，SAITS）
result_dir = os.path.dirname(result_pth)
os.makedirs(result_dir, exist_ok=True)
os.makedirs(save_dir_path, exist_ok=True)

# =======================
# （TimesNetMAE）
# =======================
class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()
    def forward(self, y_pred, y_true):
        return torch.abs(y_pred - y_true)  # ，

custom_loss = CustomLoss().to(device)

# =======================
# （：SAITS，0）
# =======================
def train():
    # ----------------------
    # 1：（SAITSget_dataloader，batch）
    # ----------------------
    print("...")
    train_loader, test_loader, _ = get_dataloader(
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
        missing_type="blackout"
        # missing_type="random"
    )
    print("！")

    # ----------------------
    # 2：（：[B, L, C]）
    # ：L=(shape[1])，K=/(shape[2])
    # ----------------------
    first_batch = next(iter(train_loader))
    data_sample = first_batch["observed_data"].float()
    L = data_sample.shape[1]  # （time steps）→ seq_len
    K = data_sample.shape[2]  # /（num features）→ enc_in/dec_in/c_out
    nc = K  # ，
    # 
    print("="*50)
    print(f" [B, L, C]：{data_sample.shape}")
    print(f" - L：{L}，C(K)：{K}")
    print("="*50)

    # ----------------------
    # 3：TimesNet（）
    # ----------------------
    class Args:
        pass
    args = Args()
    # （：）
    args.task_name = "imputation"  # ，
    args.enc_in = K  #  = K
    args.dec_in = K  #  = K
    args.c_out = K   #  = K
    args.seq_len = L  #  = L
    args.label_len = 0  # label_len，0
    args.pred_len = 0   # pred_len，0
    # （，SAITS）
    args.d_model = embedding_dim
    args.n_heads = 8 if K >=8 else K
    args.e_layers = 2
    args.d_layers = 1
    args.d_ff = 512
    args.dropout = 0.1
    args.embed = "timeF"
    args.freq = "h"
    args.top_k = 5
    args.num_kernels = 6
    args.use_gpu = torch.cuda.is_available()

    # ----------------------
    # 4：TimesNet、
    # ----------------------
    model = Model(args).float().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.99))
    print(f"TimesNet！：{device}")

    # ----------------------
    # 5：（，SAITS）
    # ----------------------
    for epoch in range(epochs):
        print(f"\nEpoch {epoch} X1")
        model.train()
        loss_sum = 0.0

        # （，SAITS）
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch in it:
                observed_data = batch["observed_data"].float().to(device)
                observed_mask = batch["observed_mask"].float().to(device)
                
                optimizer.zero_grad()
                outputs = model(observed_data, None, None, None, observed_mask)
                loss_mask = (1 - observed_mask).bool()
                if loss_mask.sum() > 0:
                    loss = custom_loss(outputs[loss_mask], observed_data[loss_mask])
                    loss_mean = loss.sum() / loss_mask.sum()
                    loss_mean.backward()
                    optimizer.step()
                    loss_sum += loss_mean.item()
                    it.set_postfix({"train_loss": f"{loss_mean.item():.4f}"})
                else:
                    it.set_postfix({"train_loss": "0.0000"})

        # 
        avg_train_loss = loss_sum / len(train_loader) if len(train_loader) > 0 else 0.0
        print(f"Epoch {epoch}  | ：{avg_train_loss:.4f}")

        # ----------------------
        # （SAITS：）
        # 1. batch["origin_mask"]gt_mask，SAITS
        # 2. ：，（SAITS）
        # 3. SAITSscaler/mean_scaler
        # 4. 、SAITS
        # ----------------------
        model.eval()
        # （SAITS7）
        mse_total = mae_total = er_total = rse_total = rmse_total = mape_total = mspe_total = 0
        evalpoints_total = 0
        # （SAITS，/）
        all_target = []
        all_evalpoint = []
        all_observed_point = []

        # （SAITS）
        time_evaluate_start = time.time()

        with torch.no_grad():  # ，
            for batch in test_loader:
                # +（SAITS）
                observed_data = batch["observed_data"].float().to(device)
                observed_mask = batch["observed_mask"].float().to(device)
                gt_mask = batch["origin_mask"].float().to(device)  # origin_mask，SAITS
                observed_point = batch["observed_mask"].float().to(device)  # ，SAITS

                # TimesNet（，）
                outputs = model(observed_data, None, None, None, observed_mask)
                samples_final = outputs  # ，SAITSsamples_final
                c_target = observed_data  # ，SAITS
                eval_points = gt_mask  # =，SAITS（gt_mask=1，0）

                # （SAITS，[B, L, K]）
                samples_final = samples_final.permute(0, 1, 2) if samples_final.dim() == 3 else samples_final
                c_target = c_target.permute(0, 1, 2) if c_target.dim() == 3 else c_target
                eval_points = eval_points.permute(0, 1, 2) if eval_points.dim() == 3 else eval_points
                observed_point = observed_point.permute(0, 1, 2) if observed_point.dim() == 3 else observed_point

                # （SAITS，）
                all_target.append(c_target)
                all_evalpoint.append(eval_points)
                all_observed_point.append(observed_point)

                # （SAITS，scaler=1，mean_scaler=0）
                scaler = 1
                mean_scaler = 0

                # （，SAITS，）
                # ：eval_points=1（），SAITS
                mse_current = (torch.abs((samples_final - c_target)) * eval_points) ** 2 * (scaler ** 2)
                mae_current = (torch.abs((samples_final - c_target) * eval_points)) * scaler
                er_current = torch.abs((samples_final - c_target)) * eval_points * scaler
                rmse_current = torch.sqrt(mse_current)
                # 0（SAITS，c_target=01e-8）
                c_target_safe = torch.where(c_target == 0, torch.tensor(1e-8).to(device), c_target)
                rse_current = (torch.abs((samples_final - c_target_safe)**2) / (c_target_safe**2) * eval_points) * (scaler**2)
                mape_current = (torch.abs((samples_final - c_target_safe)/c_target_safe) * eval_points) * scaler * 100
                mspe_current = ((torch.abs((samples_final - c_target_safe)/c_target_safe)**2) * eval_points) * (scaler**2) * 100

                # （，SAITS，）
                mse_total += mse_current.sum().item()
                mae_total += mae_current.sum().item()
                er_total += er_current.sum().item()
                rse_total += rse_current.sum().item()
                rmse_total += rmse_current.sum().item()
                mape_total += mape_current.sum().item()
                mspe_total += mspe_current.sum().item()
                evalpoints_total += eval_points.sum().item()  # （）

        # （SAITS：/）
        if evalpoints_total > 0:
            RMSE = rmse_total / evalpoints_total
            MAE = mae_total / evalpoints_total
            ER = er_total / evalpoints_total
            RSE = rse_total / evalpoints_total
            MSE = mse_total / evalpoints_total
            MAPE = mape_total / evalpoints_total
            MSPE = mspe_total / evalpoints_total
        else:
            # ，SAITS
            RMSE = MAE = ER = RSE = MSE = MAPE = MSPE = 0.0
            print(f"⚠️  Epoch {epoch} （evalpoints_total=0），0")

        # （SAITS）
        print(f"Eval finished. RMSE={RMSE:.4f}, MAE={MAE:.4f}, ER={ER:.4f}")

        # ----------------------
        # （SAITS、、）
        # ----------------------
        try:
            with open(result_pth, 'a+', encoding='utf-8') as f:
                f.write(f"========== Epoch {epoch} ==========\n")
                f.write('!!!!X1 evaluate result!!!!\n')
                f.write(f'sample_rate: {sample_rate}\n')
                f.write(f'nc: {nc}\n')
                f.write(f'embedding_dim(R): {embedding_dim}\n')
                f.write(f'test er: {ER:.14f}\n')
                f.write(f'test_mae: {MAE:.14f}\n')
                f.write(f'test_mse: {MSE:.14f}\n')
                f.write(f'test_rse: {RSE:.14f}\n')
                f.write(f'test_rmse: {RMSE:.14f}\n')
                f.write(f'test_mape: {MAPE:.14f}\n')
                f.write(f'test_mspe: {MSPE:.14f}\n')

            # （SAITS，4）
            time_evaluate = time.time() - time_evaluate_start
            with open(result_pth, 'a+', encoding='utf-8') as f:
                f.write(f'evaluate time X1= {time_evaluate:.4f} seconds\n')
                f.write('\n')  # ，SAITS
            print(f"Epoch {epoch} : {result_pth}")

        except Exception as e:
            print(f"⚠️  ！: {e}")

        # ----------------------
        # （SAITSpickle、）
        # ----------------------
        with open(os.path.join(save_dir_path, f"generated_outputs_epoch{epoch}.pk"), "wb") as f:
            # （SAITS，tensorcpu）
            all_target = torch.cat(all_target, dim=0).cpu()
            all_evalpoint = torch.cat(all_evalpoint, dim=0).cpu()
            all_observed_point = torch.cat(all_observed_point, dim=0).cpu()
            # SAITS，
            pickle.dump([samples_final.cpu(), all_target, all_evalpoint, all_observed_point, scaler, mean_scaler], f)

# =======================
# （SAITS，）
# =======================
if __name__ == "__main__":
    train()
    print("\n" + "="*60)
    print("TimesNet！")
    print(f"：{result_pth}")
    print(f"：{save_dir_path}")
    print("="*60)