import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0, smooth=1e-5,
                 dice_weight=1.0, focal_weight=1.0, use_soft_labels=True):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.use_soft_labels = use_soft_labels
        self.bce_loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        if inputs.shape != targets.shape:
            targets = F.interpolate(
                targets,
                size=inputs.shape[2:],
                mode='trilinear',
                align_corners=False
            )

        if not self.use_soft_labels:
            targets = (targets > 0.5).float()

        # Focal
        bce_loss = self.bce_loss_fn(inputs, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        focal_loss = focal_loss.mean()

        # Dice
        probs = torch.sigmoid(inputs)
        probs = probs.clamp(min=1e-4, max=1.0 - 1e-4)
        dims = tuple(range(2, inputs.ndim))

        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice_score.mean()

        return self.focal_weight * focal_loss + self.dice_weight * dice_loss


# Efficient Tversky Loss
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        if inputs.shape != targets.shape:
            targets = F.interpolate(
                targets,
                size=inputs.shape[2:],
                mode='trilinear',
                align_corners=False
            )

        targets = (targets > 0.5).float()

        probs = torch.sigmoid(inputs)
        dims = tuple(range(2, inputs.ndim))

        TP = (probs * targets).sum(dim=dims)
        FP = (probs * (1 - targets)).sum(dim=dims)
        FN = ((1 - probs) * targets).sum(dim=dims)

        tversky = (TP + self.smooth) / (
            TP + self.alpha * FP + self.beta * FN + self.smooth
        )

        return 1 - tversky.mean()
        
        
class BoundaryLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):

        probs = torch.sigmoid(logits)

        gradient_pred = torch.abs(
            F.conv3d(
                probs,
                weight=torch.ones((1,1,3,3,3), device=probs.device),
                padding=1
            )
        )

        gradient_gt = torch.abs(
            F.conv3d(
                targets,
                weight=torch.ones((1,1,3,3,3), device=targets.device),
                padding=1
            )
        )

        loss = torch.mean((gradient_pred - gradient_gt) ** 2)

        return loss

class DiceBCELoss(nn.Module):

    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):

        probs = torch.sigmoid(logits)

        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probs.sum() + targets.sum() + self.smooth
        )

        dice_loss = 1 - dice

        bce_loss = self.bce(logits.view(-1), targets)

        return dice_loss + bce_loss

