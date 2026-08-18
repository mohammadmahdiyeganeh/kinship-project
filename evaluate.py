import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader

from config import (
    KINFACE1_ROOT, KINFACE2_ROOT,
    BATCH_SIZE, BEST_MODEL_PATH, LOG_DIR,
    SEED, NUM_WORKERS, NEG_RATIO, NUM_CLASSES,
)
from data_loader import (
    build_pairs, get_transforms,
    get_tta_transforms, KinshipDataset,
)
from model import KinshipModel
from utils import (
    set_seed, get_logger, get_device,
    compute_metrics, plot_confusion_matrix,
    plot_roc_curves, plot_per_class_metrics,
    plot_metrics_summary,
)


@torch.no_grad()
def evaluate_with_tta(model, test_pairs, device, logger):
    model.eval()
    tta_transforms = get_tta_transforms()
    criterion      = nn.CrossEntropyLoss()

    all_labels = []
    all_preds  = []
    all_probs  = []
    total_loss = 0.0
    total      = 0

    logger.info(f"TTA با {len(tta_transforms)} transform ...")

    for idx, (img1_path, img2_path, label) in enumerate(test_pairs):
        if (idx + 1) % 100 == 0:
            logger.info(f"  [{idx+1}/{len(test_pairs)}]")

        img1_pil = Image.open(img1_path).convert("RGB")
        img2_pil = Image.open(img2_path).convert("RGB")

        tta_probs = []
        for tfm in tta_transforms:
            try:
                t1     = tfm(img1_pil).unsqueeze(0).to(device)
                t2     = tfm(img2_pil).unsqueeze(0).to(device)
                logits = model(t1, t2)
                probs  = F.softmax(logits, dim=1).squeeze(0)
                tta_probs.append(probs.cpu())
            except Exception:
                continue

        if not tta_probs:
            continue

        avg_probs       = torch.stack(tta_probs).mean(dim=0)
        predicted_class = avg_probs.argmax().item()

        label_tensor = torch.tensor([label], dtype=torch.long).to(device)
        loss         = criterion(avg_probs.unsqueeze(0).to(device), label_tensor)

        total_loss += loss.item()
        total      += 1

        all_labels.append(label)
        all_preds.append(predicted_class)
        all_probs.append(avg_probs.tolist())

    avg_loss = total_loss / max(total, 1)
    return avg_loss, all_labels, all_preds, all_probs


def evaluate(checkpoint_path: str, use_tta: bool = True) -> dict:
    set_seed(SEED)
    logger = get_logger("evaluate")
    device = get_device()

    logger.info(f"Device     : {device}")
    logger.info(f"Checkpoint : {checkpoint_path}")
    logger.info(f"TTA        : {'فعال' if use_tta else 'غیرفعال'}")

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"مدل پیدا نشد: {checkpoint_path}\n"
            "اول train.py رو اجرا کن!"
        )

    model = KinshipModel(pretrained=False, num_classes=NUM_CLASSES)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()

    logger.info(
        f"Checkpoint: epoch={state.get('epoch','?')} "
        f"| best_val_acc={state.get('best_val_acc','?')}"
    )

    #load
    logger.info("لود test pairs از KinFaceW-II ...")
    _, _, test_pairs = build_pairs(
        kinface1_root=KINFACE1_ROOT,
        kinface2_root=KINFACE2_ROOT,
        seed=SEED,
        neg_ratio=NEG_RATIO,
        use_augmented=False,
    )
    logger.info(f"تعداد test pairs: {len(test_pairs)}")

    if use_tta:
        avg_loss, all_labels, all_preds, all_probs = evaluate_with_tta(
            model, test_pairs, device, logger
        )
    else:
        test_ds     = KinshipDataset(
            test_pairs, transform=get_transforms(train=False)
        )
        test_loader = DataLoader(
            test_ds, batch_size=BATCH_SIZE, shuffle=False
        )
        criterion  = nn.CrossEntropyLoss()
        total_loss = 0.0
        total      = 0
        all_labels = []
        all_preds  = []
        all_probs  = []

        with torch.no_grad():
            for img1, img2, labels in test_loader:
                img1   = img1.to(device)
                img2   = img2.to(device)
                labels = labels.to(device)
                logits = model(img1, img2)
                probs  = F.softmax(logits, dim=1)
                loss   = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
                total      += labels.size(0)
                all_labels.extend(labels.cpu().tolist())
                all_preds.extend(logits.argmax(1).cpu().tolist())
                all_probs.extend(probs.cpu().tolist())

        avg_loss = total_loss / total

    logger.info(f"\nTest Loss: {avg_loss:.4f}")

    metrics = compute_metrics(all_labels, all_preds, all_probs, logger=logger)

    os.makedirs(LOG_DIR, exist_ok=True)
    suffix = "_tta" if use_tta else ""

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        os.path.join(LOG_DIR, f"test_confusion_matrix{suffix}.png"),
    )
    plot_roc_curves(
        all_labels, all_probs,
        os.path.join(LOG_DIR, f"test_roc_curves{suffix}.png"),
    )
    plot_per_class_metrics(
        metrics,
        os.path.join(LOG_DIR, f"test_per_class_metrics{suffix}.png"),
    )
    plot_metrics_summary(
        metrics,
        os.path.join(LOG_DIR, f"test_metrics_summary{suffix}.png"),
    )

    logger.info(f"همه نمودارها در {LOG_DIR}/ ذخیره شدن")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=BEST_MODEL_PATH)
    parser.add_argument("--no-tta",     action="store_true")
    args = parser.parse_args()
    evaluate(checkpoint_path=args.checkpoint, use_tta=not args.no_tta)