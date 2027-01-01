import torch
from tqdm import tqdm
import os

from src.training.loss import TverskyLoss, BoundaryLoss, DiceBCELoss
from src.training.validation import evaluate


def compute_loss(outputs, labels, tversky, boundary):
    # Deep supervision handling
    if isinstance(outputs, (list, tuple)):

        seg_loss = (
            tversky(outputs[0], labels)
            + 0.5 * tversky(outputs[1], labels)
            + 0.25 * tversky(outputs[2], labels)
        )

        bound_loss = boundary(outputs[0], labels)

    else:
        seg_loss = tversky(outputs, labels)
        bound_loss = boundary(outputs, labels)

    return seg_loss + 0.1 * bound_loss


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    config,
    device,
):
    epochs = config["epochs"]
    checkpoint_path = config["checkpoint_path"]
    last_ckpt_path = config.get("last_checkpoint_path", None)

    tversky = DiceBCELoss()
    boundary = BoundaryLoss()

    best_val_loss = float("inf")
    start_epoch = 0

    # RESUME LOGIC (FIXED)
    if last_ckpt_path and os.path.exists(last_ckpt_path):
        print("Resuming from last checkpoint...")
        ckpt = torch.load(last_ckpt_path, map_location=device)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        start_epoch = ckpt.get("epoch", 0)
        # FIX: load true global best, not the last epoch's loss
        best_val_loss = ckpt.get("best_val_loss", float("inf"))

        print(f"Resuming training from epoch {start_epoch + 1}")
        #print(f"Restored best_val_loss: {best_val_loss:.4f}")

    elif os.path.exists(checkpoint_path):
        print("Resuming from best checkpoint...")
        ckpt = torch.load(checkpoint_path, map_location=device)

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            # FIX: also restore best_val_loss from the best checkpoint if resuming from it
            best_val_loss = ckpt.get("best_val_loss", ckpt.get("loss", float("inf")))
            print(f"Restored best_val_loss from best checkpoint: {best_val_loss:.4f}")

    else:
        print("No previous checkpoint found. Starting fresh.")

    print("STARTING TRAINING")
    print("=" * 60)

    # TRAIN LOOP
    for epoch in range(start_epoch, epochs):

        model.train()
        running_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")

        for batch in progress_bar:

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = compute_loss(outputs, labels, tversky, boundary)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            running_loss += loss.item()

            progress_bar.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader)

        # VALIDATION (FIXED CONFIG)
        metrics = evaluate(
            model=model,
            val_loader=val_loader,
            loss_fn=tversky,
            device=device,
            config={"patch_size": config["patch_size"]}
        )

        val_loss = metrics["val_loss"]
        val_dice = metrics["dice"]

        # SCHEDULER
        if scheduler is not None:
            scheduler.step(val_loss)

        # SAVE BEST MODEL
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": val_loss,
                "best_val_loss": best_val_loss,   # FIX: persist global best
            }, checkpoint_path)

            print(f"Best model updated at epoch {epoch+1} (Val Loss: {val_loss:.4f})")

        # SAVE LAST CHECKPOINT (CRASH SAFE)
        if last_ckpt_path:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": val_loss,                 # last epoch loss (informational)
                "best_val_loss": best_val_loss,   # FIX: persist global best
            }, last_ckpt_path)

        # LOGGING
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )