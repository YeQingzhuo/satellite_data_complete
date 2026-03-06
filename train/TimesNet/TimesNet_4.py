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
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
seed_value = 42
set_seed(seed_value)

# 
batch_size = 16
test_missing_ratio = 0.99  # （SAITS）
epochs = 10
learning_rate = 1e-4
window_size = 1
stride = 1

# （SAITS，batch）
nfold = 0
nsample = 100
hist_proportion = 0.0
current_day = 2780
num = 1

# （=1-，SAITS）
sample_rate = 1 - test_missing_ratio
nc = None  # /，
embedding_dim = 128  # ，K（K2-4）

# （，SAITS，）
data_name = 'Satellite_part_3D'
result_pth = '../result#/TimesNet/Satellite/99%/result_3.txt'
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
# （+SAITS）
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
        missing_type="blackout",
    )
    print("！")

    # ----------------------
    # 2：（：[B, L, C]）
    # ：L=(shape[1])，K=/(shape[2])，
    # ----------------------
    first_batch = next(iter(train_loader))
    data_sample = first_batch["observed_data"].float()
    L = data_sample.shape[1]  # ：（time steps）→ seq_len
    K = data_sample.shape[2]  # ：/（num features）→ enc_in/dec_in/c_out
    nc = K  # ，
    # （！/）
    print("="*50)
    print(f" [B, L, C]：{data_sample.shape}")
    print(f" - L：{L}，C(K)：{K}")
    print("="*50)

    # ----------------------
    # 3：TimesNet（，）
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
    # （，）
    args.d_model = embedding_dim  # ，SAITSembedding_dim
    args.n_heads = 8 if K >=8 else K  # ，K（>）
    args.e_layers = 2  # 
    args.d_layers = 1  # 
    args.d_ff = 512  # 
    args.dropout = 0.1  # Dropout，
    args.embed = "timeF"  # ，，
    args.freq = "h"  # ，，
    args.top_k = 5  # TimesBlock，
    args.num_kernels = 6  # Inception，
    args.use_gpu = torch.cuda.is_available()  # GPU，

    # ----------------------
    # 4：TimesNet、（）
    # ----------------------
    model = Model(args).float().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.99))
    print(f"TimesNet！：{device}")

    # ----------------------
    # 5：（SAITS：→→→）
    # ----------------------
    for epoch in range(epochs):
        print(f"\nEpoch {epoch} X1")
        model.train()
        loss_sum = 0.0

        # （tqdm，batch，SAITS）
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch in it:
                # +（batch，SAITS）
                observed_data = batch["observed_data"].float().to(device)
                observed_mask = batch["observed_mask"].float().to(device)
                
                optimizer.zero_grad()
                # TimesNet（：=，mask=，None）
                outputs = model(observed_data, None, None, None, observed_mask)
                # ：（observed_mask=0），
                loss_mask = (1 - observed_mask).bool()  # ：1=，0=
                if loss_mask.sum() > 0:  # 
                    loss = custom_loss(outputs[loss_mask], observed_data[loss_mask])
                    loss_mean = loss.sum() / loss_mask.sum()  # 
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
        # （SAITS：eval++）
        # ----------------------
        model.eval()
        sum_er = sum_mae = sum_mse = sum_rse = sum_rmse = sum_mape = sum_mspe = 0.0
        evalpoints_total = 0
        time_evaluate_start = time.time()  # ，SAITS

        with torch.no_grad():  # ，
            for batch in test_loader:
                # （batch，SAITS，gt_mask）
                observed_data = batch["observed_data"].float().to(device)
                observed_mask = batch["observed_mask"].float().to(device)
                gt_mask = batch["origin_mask"].float().to(device)  # （）

                # TimesNet：
                outputs = model(observed_data, None, None, None, observed_mask)
                # ****（gt_mask=0），SAITS
                eval_mask = (1 - gt_mask).bool()
                if eval_mask.sum() > 0:
                    pred = outputs[eval_mask]
                    true = observed_data[eval_mask]
                    # （TimesNetmetric）
                    er, mae, mse, rse, rmse, mape, mspe = metric(pred, true)
                    sum_er += er.item()
                    sum_mae += mae.item()
                    sum_mse += mse.item()
                    sum_rse += rse.item()
                    sum_rmse += rmse.item()
                    sum_mape += mape.item()
                    sum_mspe += mspe.item()
                    evalpoints_total += 1

        # ----------------------
        # （SAITS：）
        # ----------------------
        if evalpoints_total > 0:
            ER = sum_er / evalpoints_total
            MAE = sum_mae / evalpoints_total
            MSE = sum_mse / evalpoints_total
            RSE = sum_rse / evalpoints_total
            RMSE = sum_rmse / evalpoints_total
            MAPE = sum_mape / evalpoints_total
            MSPE = sum_mspe / evalpoints_total
        else:
            ER = MAE = MSE = RSE = RMSE = MAPE = MSPE = 0.0

        print(f" | RMSE={RMSE:.4f} | MAE={MAE:.4f} | ER={ER:.4f}")

        # ----------------------
        # （SAITS，，utf-8）
        # ----------------------
        try:
            with open(result_pth, 'a+', encoding='utf-8') as f:
                f.write(f"========== Epoch {epoch} ==========\n")
                f.write('!!!!X1 evaluate result!!!!\n')
                f.write(f'sample_rate: {sample_rate}\n')
                f.write(f'nc: {nc}\n')
                f.write(f'embedding_dim(R): {embedding_dim}\n')
                f.write(f'test er: {ER:.4f}\n')
                f.write(f'test_mae: {MAE:.4f}\n')
                f.write(f'test_mse: {MSE:.4f}\n')
                f.write(f'test_rse: {RSE:.4f}\n')
                f.write(f'test_rmse: {RMSE:.4f}\n')
                f.write(f'test_mape: {MAPE:.4f}\n')
                f.write(f'test_mspe: {MSPE:.4f}\n')

            # （SAITS，）
            time_evaluate = time.time() - time_evaluate_start
            with open(result_pth, 'a+', encoding='utf-8') as f:
                f.write(f'evaluate time X1= {time_evaluate:.4f} seconds\n')
                f.write('\n')  # ，
            print(f"Epoch {epoch} ：{result_pth}")

        except Exception as e:
            print(f"⚠️  ！：{e}")

        # ----------------------
        # （SAITSpickle，）
        # ----------------------
        with open(os.path.join(save_dir_path, f"generated_outputs_epoch{epoch}.pk"), "wb") as f:
            pickle.dump({
                "epoch": epoch,
                "train_avg_loss": avg_train_loss,
                "eval_metrics": {
                    "ER": ER, "MAE": MAE, "MSE": MSE,
                    "RSE": RSE, "RMSE": RMSE, "MAPE": MAPE, "MSPE": MSPE
                },
                "data_dim": {"L": L, "K": K},
                "model_params": {"enc_in": K, "d_model": embedding_dim}
            }, f)

# =======================
# （，SAITS，）
# =======================
if __name__ == "__main__":
    train()
    print("\n" + "="*60)
    print("TimesNet！")
    print(f"：{result_pth}")
    print(f"：{save_dir_path}")
    print("="*60)