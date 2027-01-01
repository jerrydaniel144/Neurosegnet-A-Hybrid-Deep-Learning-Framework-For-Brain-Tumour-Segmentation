import torch
import numpy as np

from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.transforms import Activations
from monai.inferers import sliding_window_inference

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, accuracy_score
)


def evaluate(model, val_loader, loss_fn, device, config=None):

    model.eval()
    val_loss = 0.0

    # SAFE METRICS INITIALIZATION
    dice_metric = DiceMetric(
        include_background=False,
        reduction="mean",
        get_not_nans=False
    )

    hd95_metric = HausdorffDistanceMetric(
        include_background=False,
        percentile=95.0,
        reduction="mean",
        directed=False
    )

    sigmoid = Activations(sigmoid=True)

    precision_vals = []
    recall_vals = []
    f1_vals = []
    specificity_vals = []
    accuracy_vals = []

    # ROBUST ROI SIZE HANDLING
    roi_size = (128, 128, 128)

    if config is not None:
        roi_size = config.get("patch_size", roi_size)

    with torch.no_grad():

        for batch in val_loader:

            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            labels = (labels > 0.5).float()

            # Sliding window inference (safe)
            logits = sliding_window_inference(
                inputs=inputs,
                roi_size=roi_size,
                sw_batch_size=1,
                predictor=model,
                overlap=0.5
            )

            loss = loss_fn(logits, labels)
            val_loss += loss.item()

            outputs = sigmoid(logits)

            preds_bin = (outputs > 0.45).float()
            labels_bin = (labels > 0.45).float()

            # Shape safety
            if preds_bin.shape != labels_bin.shape:
                labels_bin = torch.nn.functional.interpolate(
                    labels_bin.float(),
                    size=preds_bin.shape[2:],
                    mode="nearest"
                )

            # DICE (GPU OK)
            dice_metric(y_pred=preds_bin, y=labels_bin)

            # HD95 (FORCED CPU — CRITICAL FIX)
            preds_cpu = preds_bin.detach().cpu()
            labels_cpu = labels_bin.detach().cpu()

            # Skip invalid cases (prevents NaNs / crashes)
            if preds_cpu.sum() > 0 and labels_cpu.sum() > 0:
                hd95_metric(y_pred=preds_cpu, y=labels_cpu)

            # SKLEARN METRICS
            for p, l in zip(preds_cpu, labels_cpu):

                p_np = p.numpy().astype(int).ravel()
                l_np = l.numpy().astype(int).ravel()

                accuracy_vals.append(accuracy_score(l_np, p_np))
                precision_vals.append(precision_score(l_np, p_np, zero_division=0))
                recall_vals.append(recall_score(l_np, p_np, zero_division=0))
                f1_vals.append(f1_score(l_np, p_np, zero_division=0))

                cm = confusion_matrix(l_np, p_np, labels=[0, 1])

                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                else:
                    tn, fp, fn, tp = 0, 0, 0, 0

                spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                specificity_vals.append(spec)

    # FINAL METRICS (SAFE AGGREGATION)
    metrics = {
        "val_loss": val_loss / len(val_loader),
        "dice": dice_metric.aggregate().item(),
        "hd95": hd95_metric.aggregate().item() if len(hd95_metric.get_buffer()) > 0 else 0.0,
        "precision": float(np.mean(precision_vals)) if precision_vals else 0.0,
        "recall": float(np.mean(recall_vals)) if recall_vals else 0.0,
        "specificity": float(np.mean(specificity_vals)) if specificity_vals else 0.0,
        "f1_score": float(np.mean(f1_vals)) if f1_vals else 0.0,
        "accuracy": float(np.mean(accuracy_vals)) if accuracy_vals else 0.0,
    }

    dice_metric.reset()
    hd95_metric.reset()

    return metrics