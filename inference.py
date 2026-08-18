import os
import sys
import argparse

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

from config import (
    BEST_MODEL_PATH, CLASS_NAMES, CLASS_NAMES_FA,
    CLASS_EMOJIS, NUM_CLASSES,
)
from data_loader import get_transforms, get_tta_transforms
from model import KinshipModel
from utils import get_device


def predict(
    img1_path:       str,
    img2_path:       str,
    checkpoint_path: str          = BEST_MODEL_PATH,
    device:          torch.device = None,
    use_tta:         bool         = True,
) -> dict:
    if device is None:
        device = get_device()

    for path in (img1_path, img2_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"عکس پیدا نشد: {path}")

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

    img1_pil = Image.open(img1_path).convert("RGB")
    img2_pil = Image.open(img2_path).convert("RGB")

    with torch.no_grad():
        if use_tta:
            tta_transforms = get_tta_transforms()
            all_probs      = []
            for tfm in tta_transforms:
                try:
                    t1     = tfm(img1_pil).unsqueeze(0).to(device)
                    t2     = tfm(img2_pil).unsqueeze(0).to(device)
                    logits = model(t1, t2)
                    probs  = F.softmax(logits, dim=1).squeeze(0)
                    all_probs.append(probs.cpu())
                except Exception:
                    continue
            avg_probs = torch.stack(all_probs).mean(dim=0)
        else:
            tfm       = get_transforms(train=False)
            t1        = tfm(img1_pil).unsqueeze(0).to(device)
            t2        = tfm(img2_pil).unsqueeze(0).to(device)
            logits    = model(t1, t2)
            avg_probs = F.softmax(logits, dim=1).squeeze(0).cpu()

    predicted_class = avg_probs.argmax().item()
    confidence      = avg_probs[predicted_class].item()

    return {
        "predicted_class":    predicted_class,
        "predicted_label":    CLASS_NAMES[predicted_class],
        "predicted_label_fa": CLASS_NAMES_FA[predicted_class],
        "emoji":              CLASS_EMOJIS[predicted_class],
        "probabilities":      avg_probs.tolist(),
        "confidence":         confidence,
        "tta_used":           use_tta,
    }


def print_result(result: dict, img1_path: str, img2_path: str) -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print("  KINSHIP RECOGNITION RESULT")
    print(sep)
    print(f"  عکس ۱ : {img1_path}")
    print(f"  عکس ۲ : {img2_path}")
    print(f"  TTA   : {'فعال' if result['tta_used'] else 'غیرفعال'}")
    print(sep)
    print(
        f"\n  {result['emoji']}  "
        f"{result['predicted_label']} "
        f"({result['predicted_label_fa']})"
    )
    print(f"  اطمینان: {result['confidence'] * 100:.1f}%\n")
    print("  احتمال هر کلاس:")
    print(f"  {'─'*50}")
    for i, prob in enumerate(result["probabilities"]):
        bar    = "█" * int(prob * 30)
        pad    = "░" * (30 - len(bar))
        marker = " ◄" if i == result["predicted_class"] else ""
        print(
            f"  {CLASS_EMOJIS[i]} [{i}] "
            f"{CLASS_NAMES[i]:<20} "
            f"{prob * 100:5.1f}% "
            f"{bar}{pad}{marker}"
        )
    print(f"\n{sep}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Kinship Recognition"
    )
    parser.add_argument("--img1",       type=str, required=True)
    parser.add_argument("--img2",       type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=BEST_MODEL_PATH)
    parser.add_argument("--no-tta",     action="store_true")
    args = parser.parse_args()

    try:
        result = predict(
            img1_path=args.img1,
            img2_path=args.img2,
            checkpoint_path=args.checkpoint,
            use_tta=not args.no_tta,
        )
        print_result(result, args.img1, args.img2)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()