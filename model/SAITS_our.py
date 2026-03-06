# model/SAITS_Satellite.py
import torch
import torch.nn as nn
from model.SAITS_original import SAITS


class SAITS_Satellite(nn.Module):
    """
    Wrapper to make SAITS compatible with CSDI training & evaluation pipeline
    """

    def __init__(self, config, device):
        super().__init__()
        self.device = device

        self.n_steps = config["model"]["time_steps"]
        self.n_features = config["model"]["num_features"]

        self.model = SAITS(
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=256,
            n_layers=4,
            n_heads=4,
            dropout=0.1,
        ).to(device)

        self.criterion = nn.MSELoss(reduction="none")

    # =========================
    # Training (X1 / X2 )
    # =========================
    def forward(self, batch, missing_type, is_train=1):
        """
        Required by your training loop

        return:
            loss: scalar tensor
            index: None (for nan debug compatibility)
        """
        data = batch["observed_data"].to(self.device)   # (B, K, L)
        mask = batch["observed_mask"].to(self.device)   # (B, K, L)

        output = self.model(data, mask)

        # only compute loss on missing points
        loss_matrix = self.criterion(output, data)
        loss = (loss_matrix * (1 - mask)).mean()

        return loss, None

    # =========================
    # Evaluation (fake diffusion samples)
    # =========================
    def evaluate(self, batch, hist_proportion, nsample):
        """
        Output format must match CSDI:
        samples:        (B, nsample, K, L)
        samples_final:  (B, K, L)
        """
        data = batch["observed_data"].to(self.device)
        mask = batch["observed_mask"].to(self.device)
        eval_mask = batch["gt_mask"].to(self.device)
        observed_time = batch["timepoints"]

        output = self.model(data, mask)   # (B, K, L)

        # SAITS is deterministic → repeat
        samples = output.unsqueeze(1).repeat(1, nsample, 1, 1)
        samples_final = output

        return (
            samples,
            samples_final,
            data,
            eval_mask,
            mask,
            observed_time,
        )


class SAITS_PM25(nn.Module):
    """
    Wrapper to make SAITS compatible with CSDI training & evaluation pipeline
    """

    def __init__(self, config, device):
        super().__init__()
        self.device = device

        self.n_steps = config["model"]["time_steps"]
        self.n_features = config["model"]["num_features"]

        self.model = SAITS(
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=256,
            n_layers=4,
            n_heads=4,
            dropout=0.1,
        ).to(device)

        self.criterion = nn.MSELoss(reduction="none")

    # =========================
    # Training (X1 / X2 )
    # =========================
    def forward(self, batch, missing_type, is_train=1):
        """
        Required by your training loop

        return:
            loss: scalar tensor
            index: None (for nan debug compatibility)
        """
        data = batch["observed_data"].to(self.device)   # (B, K, L)
        mask = batch["observed_mask"].to(self.device)   # (B, K, L)

        output = self.model(data, mask)

        # only compute loss on missing points
        loss_matrix = self.criterion(output, data)
        loss = (loss_matrix * (1 - mask)).mean()

        return loss, None

    # =========================
    # Evaluation (fake diffusion samples)
    # =========================
    def evaluate(self, batch, hist_proportion, nsample):
        """
        Output format must match CSDI:
        samples:        (B, nsample, K, L)
        samples_final:  (B, K, L)
        """
        data = batch["observed_data"].to(self.device)
        mask = batch["observed_mask"].to(self.device)
        eval_mask = batch["gt_mask"].to(self.device)
        observed_time = batch["timepoints"]

        output = self.model(data, mask)   # (B, K, L)

        # SAITS is deterministic → repeat
        samples = output.unsqueeze(1).repeat(1, nsample, 1, 1)
        samples_final = output

        return (
            samples,
            samples_final,
            data,
            eval_mask,
            mask,
            observed_time,
        )




class SAITS_ETTh1(nn.Module):
    """
    Wrapper to make SAITS compatible with CSDI training & evaluation pipeline
    """

    def __init__(self, config, device):
        super().__init__()
        self.device = device

        self.n_steps = config["model"]["time_steps"]
        self.n_features = config["model"]["num_features"]

        self.model = SAITS(
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=256,
            n_layers=4,
            n_heads=4,
            dropout=0.1,
        ).to(device)

        self.criterion = nn.MSELoss(reduction="none")

    # =========================
    # Training (X1 / X2 )
    # =========================
    def forward(self, batch, missing_type, is_train=1):
        """
        Required by your training loop

        return:
            loss: scalar tensor
            index: None (for nan debug compatibility)
        """
        data = batch["observed_data"].to(self.device)   # (B, K, L)
        mask = batch["observed_mask"].to(self.device)   # (B, K, L)

        output = self.model(data, mask)

        # only compute loss on missing points
        loss_matrix = self.criterion(output, data)
        loss = (loss_matrix * (1 - mask)).mean()

        return loss, None

    # =========================
    # Evaluation (fake diffusion samples)
    # =========================
    def evaluate(self, batch, hist_proportion, nsample):
        """
        Output format must match CSDI:
        samples:        (B, nsample, K, L)
        samples_final:  (B, K, L)
        """
        data = batch["observed_data"].to(self.device)
        mask = batch["observed_mask"].to(self.device)
        eval_mask = batch["gt_mask"].to(self.device)
        observed_time = batch["timepoints"]

        output = self.model(data, mask)   # (B, K, L)

        # SAITS is deterministic → repeat
        samples = output.unsqueeze(1).repeat(1, nsample, 1, 1)
        samples_final = output

        return (
            samples,
            samples_final,
            data,
            eval_mask,
            mask,
            observed_time,
        )



class SAITS_sun(nn.Module):
    """
    Wrapper to make SAITS compatible with CSDI training & evaluation pipeline
    """

    def __init__(self, config, device):
        super().__init__()
        self.device = device

        self.n_steps = config["model"]["time_steps"]
        self.n_features = config["model"]["num_features"]

        self.model = SAITS(
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=256,
            n_layers=4,
            n_heads=4,
            dropout=0.1,
        ).to(device)

        self.criterion = nn.MSELoss(reduction="none")

    # =========================
    # Training (X1 / X2 )
    # =========================
    def forward(self, batch, missing_type, is_train=1):
        """
        Required by your training loop

        return:
            loss: scalar tensor
            index: None (for nan debug compatibility)
        """
        data = batch["observed_data"].to(self.device)   # (B, K, L)
        mask = batch["observed_mask"].to(self.device)   # (B, K, L)

        output = self.model(data, mask)

        # only compute loss on missing points
        loss_matrix = self.criterion(output, data)
        loss = (loss_matrix * (1 - mask)).mean()

        return loss, None

    # =========================
    # Evaluation (fake diffusion samples)
    # =========================
    def evaluate(self, batch, hist_proportion, nsample):
        """
        Output format must match CSDI:
        samples:        (B, nsample, K, L)
        samples_final:  (B, K, L)
        """
        data = batch["observed_data"].to(self.device)
        mask = batch["observed_mask"].to(self.device)
        eval_mask = batch["gt_mask"].to(self.device)
        observed_time = batch["timepoints"]

        output = self.model(data, mask)   # (B, K, L)

        # SAITS is deterministic → repeat
        samples = output.unsqueeze(1).repeat(1, nsample, 1, 1)
        samples_final = output

        return (
            samples,
            samples_final,
            data,
            eval_mask,
            mask,
            observed_time,
        )
