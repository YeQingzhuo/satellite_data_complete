import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalBlock(nn.Module):
    """TCN ：+（）"""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.1):
        super(TemporalBlock, self).__init__()
        # 1（ConstantPad1d，）
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        # 2
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        # （）
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.padding = padding  # padding，
        self.init_weights()

    def init_weights(self):
        """"""
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_in', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_in', nonlinearity='relu')
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        """：，="""
        # 1 + （：padding，）
        out = self.conv1(x)
        out = out[:, :, :-self.padding]  # padding，=
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        # 2 + 
        out = self.conv2(out)
        out = out[:, :, :-self.padding]  # ，
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        
        # （outres，）
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    """TCN ：（）"""
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.1):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i  # （）
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            # padding：
            padding = (kernel_size - 1) * dilation_size
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1,
                                     dilation=dilation_size, padding=padding, dropout=dropout)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class TCN_Imputation(nn.Module):
    """TCN （3D：[B, L, K] → [B, L, K]，）"""
    def __init__(self, config, device):
        super(TCN_Imputation, self).__init__()
        self.num_features = config["model"]["num_features"]  # K：/
        self.time_steps = config["model"]["time_steps"]      # L：
        self.device = device
        self.kernel_size = 3
        self.dropout = 0.1
        # TCN ：，（11）
        self.num_channels = [64, 128, 64, self.num_features]
        
        # TCN （：[B, K, L]，：[B, K, L]）
        self.tcn = TemporalConvNet(num_inputs=self.num_features,
                                   num_channels=self.num_channels,
                                   kernel_size=self.kernel_size,
                                   dropout=self.dropout)
        
        # ：
        self.final_conv = nn.Conv1d(self.num_features, self.num_features, 1)
        nn.init.kaiming_normal_(self.final_conv.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, batch, missing_type=None, is_train=None):
        """
        /（SAITS，）
        batch：， observed_data [B, L, K]、observed_mask [B, L, K]
        return：loss（）/ （）
        """
        observed_data = batch["observed_data"]  # [B, L, K]
        observed_mask = batch["observed_mask"]  # [B, L, K]：1=，0=
        
        # ：TCN[B, K, L]（，）
        x = observed_data.permute(0, 2, 1).to(self.device)  # [B, K, L]
        
        # TCN （，）
        tcn_out = self.tcn(x)  # [B, K, L]
        imputed_data = self.final_conv(tcn_out)  # [B, K, L]
        imputed_data = imputed_data.permute(0, 2, 1)  # [B, L, K]
        
        if is_train == 1:
            # ：（observed_mask=0）MAE
            loss_mask = 1 - observed_mask  # [B, L, K]：1=，0=
            loss = F.l1_loss(imputed_data * loss_mask, observed_data * loss_mask, reduction='sum')
            loss = loss / (loss_mask.sum() + 1e-8)  # 
            return loss, imputed_data
        else:
            # ：
            return imputed_data

    def evaluate(self, batch, hist_proportion=0.0, nsample=100):
        """（SAITS，，）"""
        imputed_data = self.forward(batch)  # [B, L, K]
        observed_data = batch["observed_data"]
        observed_mask = batch["observed_mask"]
        origin_mask = batch["origin_mask"]
        
        # SAITS：samples_final，
        samples_final = imputed_data
        c_target = observed_data
        eval_points = origin_mask
        observed_points = observed_mask
        observed_time = torch.zeros_like(observed_mask)  # 
        
        # TCN，，samples[B, 1, L, K]
        samples = imputed_data.unsqueeze(1)
        
        return samples, samples_final, c_target, eval_points, observed_points, observed_time