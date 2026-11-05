import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List
from timm.loss import AsymmetricLossMultiLabel
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf


class WeightedBCE(nn.Module):
    def __init__(
        self,
        device,
        frequency_weights: torch.tensor,
        loss_config: OmegaConf,
    ):
        """
        Initializes the CustomBCE loss class.

        Parameters:
        - weights (list or tensor): Weights for each target in the shape (17,).
        """
        super(WeightedBCE, self).__init__()
        self.loss_config = loss_config
        self.set_lambdas()

        if self.loss_config.use_frequency_weights:
            frequency_weights /= frequency_weights.max()
            if self.cls_lambda > 0:
                frequency_weights[0] = 1
            if self.artery_lambda > 0:
                frequency_weights[1:3] /= frequency_weights[1:3].max()
            if self.segment_lambda > 0:
                frequency_weights[3:] /= frequency_weights[3:].max()
        else:
            frequency_weights = torch.ones(frequency_weights.shape)
        self.frequency_weights = frequency_weights.to(device)
        print(f"Loss weights: {frequency_weights}")
        print(
            f"Loss lambdas: cls {self.cls_lambda}, artery: {self.artery_lambda}, segment: {self.segment_lambda}"
        )

    def set_lambdas(self):

        self.cls_lambda = self.loss_config.cls_lambda
        self.artery_lambda = self.loss_config.artery_lambda
        self.segment_lambda = self.loss_config.segment_lambda
        assert (
            abs(sum([self.cls_lambda, self.artery_lambda, self.segment_lambda]) - 1)
            < 1e-4
        )

    def forward(self, logits, targets):

        loss = F.binary_cross_entropy_with_logits(
            logits, targets.float(), reduction="none", pos_weight=self.frequency_weights
        )
        if len(loss.shape) == 1:
            loss = loss[:, None]  # cls mil, [bs] -> [bs, 1]

        total_loss, loss_dict = 0, {}
        if self.cls_lambda > 0:
            cls_loss = loss[:, 0].mean()
            loss_dict.update(
                {"cls_loss": cls_loss, "scaled_cls_loss": self.cls_lambda * cls_loss}
            )
            total_loss += loss_dict["scaled_cls_loss"]
        if self.artery_lambda > 0:
            artery_loss = loss[:, 1:3].mean()
            loss_dict.update(
                {
                    "artery_loss": artery_loss,
                    "scaled_artery_loss": self.artery_lambda * artery_loss,
                }
            )
            total_loss += loss_dict["scaled_artery_loss"]
        if self.segment_lambda > 0:
            segment_loss = loss[:, 3:].mean()
            loss_dict.update(
                {
                    "segment_loss": segment_loss,
                    "scaled_segment_loss": self.segment_lambda * segment_loss,
                }
            )
            total_loss += loss_dict["scaled_segment_loss"]
        loss_dict["total_loss"] = total_loss

        return total_loss, loss_dict


class FocalLoss(WeightedBCE):
    def __init__(
        self,
        gamma: float,
        device,
        weights: torch.tensor,
        weight_strategy: str,
        cls_weight: float,
    ):
        super().__init__(
            device=device,
            weights=weights,
            cls_weight=cls_weight,
            weight_strategy=weight_strategy,
        )
        print("-----   Focal Loss Used   -----")
        self.gamma = gamma
        self.epsilon = 1e-8

    def forward(self, logits, targets):
        # Convert logits to probabilities
        targets = targets.float()
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.weights
        )

        probs = torch.clamp(torch.sigmoid(logits), self.epsilon, 1.0 - self.epsilon)

        # Apply the focal loss factor
        pt = torch.where(
            targets == 1, probs, 1 - probs
        )  # Probability of the true class
        focal_factor = (1 - pt).pow(self.gamma)
        loss = focal_factor * bce_loss
        return loss.mean()


if __name__ == "__main__":
    loss_config = OmegaConf.create(
        {
            "use_frequency_weights": False,
            "segment_lambda": 0.5,
            "artery_lambda": 0.5,
            "cls_lambda": 0.5,
        }
    )
    frequency_weights = torch.ones((12))
    frequency_weights[6:] = 0.5

    l = WeightedBCE(
        device=torch.device("cpu"),
        frequency_weights=frequency_weights,
        loss_config=loss_config,
    )
