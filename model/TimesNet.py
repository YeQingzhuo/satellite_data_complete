import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
import numpy as np
from layers.Embed import DataEmbedding
from layers.Conv_Blocks import Inception_Block_V1
from scipy.ndimage import gaussian_filter


device = torch.device("cuda:0")
# print(torch.cuda.is_available())

def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1)
    # find period by amplitudes
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, configs):
        super(TimesBlock, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k
        # parameter-efficient design
        self.conv = nn.Sequential(
            Inception_Block_V1(configs.d_model, configs.d_ff,
                               num_kernels=configs.num_kernels),
            nn.GELU(),
            Inception_Block_V1(configs.d_ff, configs.d_model,
                               num_kernels=configs.num_kernels)
        ).to(device)

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)

        res = []
        for i in range(self.k):
            period = period_list[i]
            if(period == 0):
                period=1
            # padding
            if (self.seq_len + self.pred_len) % period != 0:
                length = (
                                 ((self.seq_len + self.pred_len) // period) + 1) * period
                padding = torch.zeros([x.shape[0], (length - (self.seq_len + self.pred_len)), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = (self.seq_len + self.pred_len)
                out = x
            # reshape
            out = out.reshape(B, length // period, period,
                              N).permute(0, 3, 1, 2).contiguous()
            # 2D conv: from 1d Variation to 2d Variation
            out = self.conv(out)
            # reshape back
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :(self.seq_len + self.pred_len), :])
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(
            1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * period_weight, -1)
        # residual connection
        res = res + x
        return res


class Model(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=ju_Uqw384Oq
    """

    def __init__(self, configs,is_history=False):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.model = nn.ModuleList([TimesBlock(configs)
                                    for _ in range(configs.e_layers)])
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                           configs.dropout).to(device)
        self.layer = configs.e_layers
        self.layer_norm = nn.LayerNorm(configs.d_model).to(device)

        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(
                configs.d_model, configs.c_out, bias=True).to(device)
        # self.is_history = is_history
        self.history_prob = nn.Parameter((torch.tensor(0.1)))



    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask,is_history=False):
        device = x_enc.device  #  x_enc 
        noise = torch.randn_like(x_enc) * self.history_prob
        mask = mask.to(device)
        x_enc = x_enc + noise * mask
        # mask1=torch.ones_like(x_enc).to(device)
        # if(is_history):
        #     mask1[torch.abs(x_enc) == 0.0] = 0  
        #         # 
        #     non_zero_indices = torch.nonzero(x_enc != 0.0, as_tuple=False)
        #     # mask_rate mask_rate=0.3 30%0
        #     num_to_mask = int(self.history_prob * non_zero_indices.size(0))   
        #     mask_indices = non_zero_indices[torch.randperm(non_zero_indices.size(0))[:num_to_mask]]
        #     # 0
        #     mask1[mask_indices[:, 0], mask_indices[:, 1], mask_indices[:, 2]] = 0
        #     # 021
        #     mask1[(mask1 != 0)] = 1
        # else:
        #     mask1=mask.clone()
        # Normalization from Non-stationary Transformer
        means = torch.sum(x_enc, dim=1) / (torch.sum(mask == 1, dim=1)+1e-5)
        means = torch.nan_to_num(means, nan=0.0)
        # print(f'torch.sum(mask == 1, dim=1): {torch.sum(mask1 == 1, dim=1)}')
        # print(f'means1: {means}')
        means = means.unsqueeze(1).detach()
        means = torch.nan_to_num(means, nan=0.0)
        # print(f'means2: {means}')
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        stdev = torch.nan_to_num(stdev, nan=0.0)
        x_enc /= stdev
        x_enc = torch.nan_to_num(x_enc, nan=0.0)
        # embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B,T,C]
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # porject back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out_np = dec_out.detach().cpu().numpy() if hasattr(dec_out, 'cpu') else np.array(dec_out)
        std_dev = np.std(dec_out_np)
#  dec_out 
        sigma = std_dev * 0.5  # ，
        dec_out_denoised = gaussian_filter(dec_out_np, sigma=sigma)

        # 
        dec_out_denoised = torch.tensor(dec_out_denoised).to(dec_out.device) if hasattr(dec_out, 'device') else dec_out_denoised
        return dec_out
    

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None,is_history=False):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec,)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(
                x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None
