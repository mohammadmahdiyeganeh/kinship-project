import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import (
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    BACKBONE_LR_FACTOR, UNFREEZE_EPOCH, PATIENCE,
    BEST_MODEL_PATH, LAST_MODEL_PATH, LOG_DIR,
    SEED, NUM_WORKERS, VAL_SPLIT, NEG_RATIO, NUM_CLASSES,
    DROPOUT_RATE, DISABLE_FULL_UNFREEZE,
)
from data_loader import get_dataloaders
from model import KinshipModel
from utils import (
    set_seed, get_logger, get_device, save_checkpoint,
    compute_metrics, plot_training_curves,
    plot_confusion_matrix, plot_roc_curves,
    plot_per_class_metrics, plot_metrics_summary,
)

#focal loss
class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing,
            reduction="none",
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = logits.float()

        ce = self.ce(logits, targets)
        ce = torch.clamp(ce, min=1e-8, max=100.0)

        pt = torch.exp(-ce)
        pt = torch.clamp(pt, min=1e-7, max=1.0)

        focal = (1.0 - pt) ** self.gamma * ce #formol

        if torch.isnan(focal).any():
            return ce.mean()

        return focal.mean()


def mixup_data(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.2,
):
    lam = float(
        torch.distributions.Beta(
            torch.tensor(alpha),
            torch.tensor(alpha),
        ).sample()
    )
    lam = max(lam, 1.0 - lam)

    idx = torch.randperm(x1.size(0), device=x1.device)
    mixed_x1 = lam * x1 + (1.0 - lam) * x1[idx]
    mixed_x2 = lam * x2 + (1.0 - lam) * x2[idx]
    return mixed_x1, mixed_x2, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def make_scheduler(optimizer):
    return ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
    )


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    logger,
    scaler,
    accumulation_steps: int = 4,
    use_mixup: bool = False,
    epoch: int = 1,
):
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (img1, img2, labels) in enumerate(loader):
        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast("cuda"):
            if use_mixup and torch.rand(1).item() > 0.5:
                img1_m, img2_m, y_a, y_b, lam = mixup_data(
                    img1, img2, labels, alpha=0.2
                )
                logits = model(img1_m, img2_m)
                loss   = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                logits = model(img1, img2)
                loss   = criterion(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(
                    f"NaN/Inf loss در batch {batch_idx} - skip"
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            loss = loss / accumulation_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % accumulation_steps == 0 \
                or (batch_idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        real_loss   = loss.item() * accumulation_steps
        total_loss += real_loss * labels.size(0)

        with torch.no_grad():
            correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 100 == 0:
            logger.debug(
                f"  Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                f"loss={real_loss:.4f}"
            )

    if total == 0:
        return float("nan"), 0.0

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0
    all_labels = []
    all_preds  = []
    all_probs  = []

    for img1, img2, labels in loader:
        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(img1, img2).float()
        probs  = torch.softmax(logits, dim=1)
        loss   = criterion(logits, labels)

        if torch.isnan(loss) or torch.isinf(loss):
            continue

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    if total == 0:
        return float("nan"), 0.0, [], [], []

    return (
        total_loss / total,
        correct / total,
        all_labels,
        all_preds,
        all_probs,
    )


def main():
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding="utf-8",
            errors="replace",
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer,
            encoding="utf-8",
            errors="replace",
        )

    set_seed(SEED)
    logger = get_logger("train")
    device = get_device()

    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU  : {torch.cuda.get_device_name(0)}")
        logger.info(
            f"VRAM : "
            f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB"
        )
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    logger.info("ساخت DataLoader ها ...")
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_split=VAL_SPLIT,
        seed=SEED,
        neg_ratio=NEG_RATIO,
        use_augmented=True,
    )
    logger.info(
        f"Train: {len(train_loader)} batch | "
        f"Val: {len(val_loader)} batch"
    )

    logger.info("ساخت مدل ...")
    model = KinshipModel(
        pretrained=True,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT_RATE,
    ).to(device)

    criterion = FocalLoss(
        gamma=2.0,
        label_smoothing=0.05,
        num_classes=NUM_CLASSES,
    )

    scaler             = GradScaler("cuda")
    accumulation_steps = 4

    resume_checkpoint_path = os.path.join(
        LOG_DIR, "resume_checkpoint.pt"
    )

    start_epoch      = 1
    best_val_acc     = 0.0
    best_val_loss    = float("inf")
    epochs_no_improv = 0
    train_losses     = []
    val_losses       = []
    train_accs       = []
    val_accs         = []
    phase            = 1
    epoch            = 0
    #freez
    model.freeze_backbone()
    logger.info(f"Backbone فریز شد ({UNFREEZE_EPOCH} epoch اول)")

    param_groups = model.get_param_groups(LEARNING_RATE, BACKBONE_LR_FACTOR)
    optimizer = optim.AdamW(
        param_groups,
        weight_decay=WEIGHT_DECAY,
        eps=1e-8,
    )
    scheduler = make_scheduler(optimizer)

    if os.path.exists(resume_checkpoint_path):
        logger.info(
            f"چک‌پوینت قبلی یافت شد: {resume_checkpoint_path}"
        )
        checkpoint  = torch.load(
            resume_checkpoint_path, map_location=device
        )
        start_epoch = checkpoint["epoch"] + 1
        phase       = checkpoint.get("phase", 1)

        if phase == 2:
            model.unfreeze_last_n_blocks(n=3)
        elif phase == 3:
            model.unfreeze_backbone()

        lr_factor = 0.1 if phase == 3 else 1.0
        param_groups = model.get_param_groups(
            LEARNING_RATE * lr_factor,
            BACKBONE_LR_FACTOR,
        )
        optimizer = optim.AdamW(
            param_groups,
            weight_decay=WEIGHT_DECAY,
            eps=1e-8,
        )
        scheduler = make_scheduler(optimizer)

        model.load_state_dict(checkpoint["model_state_dict"])
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        except Exception as e:
            logger.warning(f"لود optimizer/scheduler ناموفق: {e}")
            logger.warning("با state جدید ادامه میدیم")

        best_val_acc     = checkpoint.get("best_val_acc", 0.0)
        best_val_loss    = checkpoint.get("best_val_loss", float("inf"))
        epochs_no_improv = checkpoint.get("epochs_no_improv", 0)
        train_losses     = checkpoint.get("train_losses", [])
        val_losses       = checkpoint.get("val_losses", [])
        train_accs       = checkpoint.get("train_accs", [])
        val_accs         = checkpoint.get("val_accs", [])

        logger.info(
            f"ادامه آموزش از Epoch {start_epoch} (Phase {phase})"
        )
    else:
        logger.info("آموزش از ابتدا (Epoch 1)")

    logger.info(f"شروع آموزش برای {NUM_EPOCHS} epoch")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        t0 = time.time()
        #unfreez
        if epoch == UNFREEZE_EPOCH + 1 and phase == 1:
            model.unfreeze_last_n_blocks(n=3)
            logger.info(f"Epoch {epoch}: 3 block آخر آزاد شد")
            param_groups = model.get_param_groups(
                LEARNING_RATE, BACKBONE_LR_FACTOR
            )
            optimizer = optim.AdamW(
                param_groups,
                weight_decay=WEIGHT_DECAY,
                eps=1e-8,
            )
            scheduler = make_scheduler(optimizer)
            phase = 2

        if (not DISABLE_FULL_UNFREEZE and
                epoch == NUM_EPOCHS // 2 and phase == 2):
            model.unfreeze_backbone()
            logger.info(f"Epoch {epoch}: کل backbone آزاد شد")
            param_groups = model.get_param_groups(
                LEARNING_RATE * 0.1, BACKBONE_LR_FACTOR
            )
            optimizer = optim.AdamW(
                param_groups,
                weight_decay=WEIGHT_DECAY,
                eps=1e-8,
            )
            scheduler = make_scheduler(optimizer)
            phase = 3

        use_mixup = (phase >= 2)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, logger, scaler,
            accumulation_steps=accumulation_steps,
            use_mixup=use_mixup,
            epoch=epoch,
        )

        val_loss, val_acc, val_labels, val_preds, val_probs = validate(
            model, val_loader, criterion, device
        )

        if not (val_acc != val_acc):
            scheduler.step(val_acc)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch [{epoch:03d}/{NUM_EPOCHS}] Phase={phase} "
            f"| train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"| lr={optimizer.param_groups[-1]['lr']:.2e} "
            f"| {elapsed:.1f}s"
        )

        val_acc_ok = not (val_acc != val_acc)
        if val_acc_ok and val_acc > best_val_acc:
            best_val_acc     = val_acc
            best_val_loss    = val_loss
            epochs_no_improv = 0
            save_checkpoint(
                {
                    "epoch":                epoch,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss":        best_val_loss,
                    "best_val_acc":         best_val_acc,
                },
                BEST_MODEL_PATH,
            )
            logger.info(
                f"  Best model saved (val_acc={val_acc:.4f})"
            )
        else:
            epochs_no_improv += 1

        save_checkpoint(
            {
                "epoch":                epoch,
                "phase":                phase,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict":    scaler.state_dict(),
                "best_val_loss":        best_val_loss,
                "best_val_acc":         best_val_acc,
                "epochs_no_improv":     epochs_no_improv,
                "train_losses":         train_losses,
                "val_losses":           val_losses,
                "train_accs":           train_accs,
                "val_accs":             val_accs,
            },
            resume_checkpoint_path,
        )

        if epochs_no_improv >= PATIENCE:
            logger.info(f"Early stopping at epoch {epoch}")
            break

    save_checkpoint(
        {
            "epoch":            epoch,
            "model_state_dict": model.state_dict(),
            "best_val_loss":    best_val_loss,
            "best_val_acc":     best_val_acc,
        },
        LAST_MODEL_PATH,
    )

    plot_training_curves(
        train_losses, val_losses,
        train_accs, val_accs,
        LOG_DIR,
    )

    logger.info("لود بهترین مدل برای ارزیابی نهایی ...")
    best_state = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])

    _, _, val_labels, val_preds, val_probs = validate(
        model, val_loader, criterion, device
    )
    metrics = compute_metrics(
        val_labels, val_preds, val_probs, logger=logger
    )

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        os.path.join(LOG_DIR, "val_confusion_matrix.png"),
    )
    plot_roc_curves(
        val_labels, val_probs,
        os.path.join(LOG_DIR, "val_roc_curves.png"),
    )
    plot_per_class_metrics(
        metrics,
        os.path.join(LOG_DIR, "val_per_class_metrics.png"),
    )
    plot_metrics_summary(
        metrics,
        os.path.join(LOG_DIR, "val_metrics_summary.png"),
    )

    logger.info(
        f"Training complete! Best val acc: {best_val_acc:.4f}"
    )


if __name__ == "__main__":
    main()