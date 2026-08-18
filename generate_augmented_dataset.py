import os
import io
import random
import shutil
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
from tqdm import tqdm

from config import (
    KINFACE1_ROOT, KINFACE2_ROOT,
    KINFACE1_AUG_ROOT, KINFACE2_AUG_ROOT,
    FOLDER_TO_LABEL, AUG_COPIES,
)


def aug_original(img: Image.Image) -> Image.Image:
    return img.copy()


def aug_blur_light(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=1.0))


def aug_blur_heavy(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=2.5))


def aug_noise(img: Image.Image) -> Image.Image:
    arr   = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, 15, arr.shape)
    arr   = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def aug_contrast_low(img: Image.Image) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(0.4)


def aug_contrast_high(img: Image.Image) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(2.0)


def aug_brightness_low(img: Image.Image) -> Image.Image:
    img = ImageEnhance.Brightness(img).enhance(0.35)
    img = ImageEnhance.Contrast(img).enhance(0.7)
    arr = np.array(img, dtype=np.float32)
    arr = np.clip(arr + np.random.normal(0, 8, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def aug_brightness_high(img: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(1.8)


def aug_flash(img: Image.Image) -> Image.Image:
    arr      = np.array(img, dtype=np.float32)
    h, w     = arr.shape[:2]
    cx       = w // 2 + random.randint(-w // 8, w // 8)
    cy       = h // 2 + random.randint(-h // 8, h // 8)
    radius   = min(h, w) // 4
    y_c, x_c = np.ogrid[:h, :w]
    dist     = np.sqrt((x_c - cx)**2 + (y_c - cy)**2)
    mask     = np.exp(-dist**2 / (2 * (radius / 2)**2))[:, :, np.newaxis]
    flash    = np.ones_like(arr) * 255
    arr      = arr * (1 - 0.6 * mask) + flash * (0.6 * mask)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def aug_jpeg_low(img: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=15)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def aug_glasses(img: Image.Image) -> Image.Image:
    img  = img.copy()
    w, h = img.size

    eye_top    = int(h * 0.25)
    eye_bottom = int(h * 0.45)
    eye_left   = int(w * 0.10)
    eye_right  = int(w * 0.90)

    img_rgba = img.convert("RGBA")
    overlay  = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_ov  = ImageDraw.Draw(overlay)

    draw_ov.ellipse(
        [eye_left, eye_top, w // 2 - 5, eye_bottom],
        fill=(15, 15, 15, 185),
    )
    draw_ov.ellipse(
        [w // 2 + 5, eye_top, eye_right, eye_bottom],
        fill=(15, 15, 15, 185),
    )
    lw = max(2, int(h * 0.012))
    draw_ov.rectangle(
        [eye_left, eye_top, w // 2 - 5, eye_bottom],
        outline=(30, 30, 30, 255), width=lw,
    )
    draw_ov.rectangle(
        [w // 2 + 5, eye_top, eye_right, eye_bottom],
        outline=(30, 30, 30, 255), width=lw,
    )

    return Image.alpha_composite(img_rgba, overlay).convert("RGB")


def aug_glasses_frame(img: Image.Image) -> Image.Image:
    img  = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    eye_top    = int(h * 0.25)
    eye_bottom = int(h * 0.45)
    lw         = max(2, int(h * 0.015))

    draw.rectangle(
        [int(w * 0.10), eye_top, w // 2 - 5, eye_bottom],
        outline=(50, 50, 50), width=lw,
    )
    draw.rectangle(
        [w // 2 + 5, eye_top, int(w * 0.90), eye_bottom],
        outline=(50, 50, 50), width=lw,
    )
    draw.line(
        [w // 2 - 5, (eye_top + eye_bottom) // 2,
         w // 2 + 5, (eye_top + eye_bottom) // 2],
        fill=(50, 50, 50), width=lw,
    )
    return img


def aug_mask_white(img: Image.Image) -> Image.Image:
    return _apply_mask(img, (255, 255, 255))


def aug_mask_black(img: Image.Image) -> Image.Image:
    return _apply_mask(img, (0, 0, 0))


def aug_mask_blue(img: Image.Image) -> Image.Image:
    return _apply_mask(img, (100, 150, 200))


def _apply_mask(img: Image.Image, color: tuple) -> Image.Image:
    w, h = img.size
    img_rgba = img.convert("RGBA")
    overlay  = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_ov  = ImageDraw.Draw(overlay)

    mask_top    = int(h * 0.45)
    mask_bottom = int(h * 0.95)
    mask_left   = int(w * 0.05)
    mask_right  = int(w * 0.95)

    draw_ov.polygon(
        [
            (mask_left,       mask_top),
            (mask_right,      mask_top),
            (mask_right - 10, mask_bottom),
            (mask_left  + 10, mask_bottom),
        ],
        fill=(*color, 220),
    )
    return Image.alpha_composite(img_rgba, overlay).convert("RGB")


def aug_flip(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def aug_blur_noise(img: Image.Image) -> Image.Image:
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    arr = np.array(img, dtype=np.float32)
    arr = np.clip(arr + np.random.normal(0, 12, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def aug_dark_blur(img: Image.Image) -> Image.Image:
    img = ImageEnhance.Brightness(img).enhance(0.4)
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    return img


def aug_flash_blur(img: Image.Image) -> Image.Image:
    img = aug_flash(img)
    img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
    return img


def aug_glasses_blur(img: Image.Image) -> Image.Image:
    img = aug_glasses(img)
    img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
    return img


def aug_mask_dark(img: Image.Image) -> Image.Image:
    img = aug_mask_white(img)
    img = ImageEnhance.Brightness(img).enhance(0.5)
    return img


ALL_AUGMENTATIONS = [
    ("original",      aug_original),
    ("blur_light",    aug_blur_light),
    ("blur_heavy",    aug_blur_heavy),
    ("noise",         aug_noise),
    ("contrast_low",  aug_contrast_low),
    ("contrast_high", aug_contrast_high),
    ("dark",          aug_brightness_low),
    ("bright",        aug_brightness_high),
    ("flash",         aug_flash),
    ("jpeg_low",      aug_jpeg_low),
    ("glasses",       aug_glasses),
    ("glasses_frame", aug_glasses_frame),
    ("mask_white",    aug_mask_white),
    ("mask_black",    aug_mask_black),
    ("mask_blue",     aug_mask_blue),
    ("flip",          aug_flip),
    ("blur_noise",    aug_blur_noise),
    ("dark_blur",     aug_dark_blur),
    ("flash_blur",    aug_flash_blur),
    ("glasses_blur",  aug_glasses_blur),
    ("mask_dark",     aug_mask_dark),
]

#shrayet sakh ofline
def augment_dataset(
    src_root: str,
    dst_root: str,
    n_copies: int = AUG_COPIES,
) -> None:
    print(f"\n{'='*60}")
    print(f"  Augmenting: {src_root}")
    print(f"  Output   : {dst_root}")
    print(f"  Copies   : {n_copies} per image")
    print(f"{'='*60}\n")

    selected_augs = [ALL_AUGMENTATIONS[0]]
    remaining     = ALL_AUGMENTATIONS[1:]
    random.shuffle(remaining)
    selected_augs += remaining[:n_copies - 1] #entekhab random chand halat

    print(f"  Augmentations انتخاب شده:")
    for name, _ in selected_augs:
        print(f"    [OK] {name}")
    print()

    images_src = os.path.join(src_root, "images")
    images_dst = os.path.join(dst_root, "images")

    if not os.path.isdir(images_src):
        raise FileNotFoundError(f"پوشه پیدا نشد: {images_src}")

    total_saved = 0
    total_error = 0

    for folder_name in FOLDER_TO_LABEL.keys():
        src_folder = os.path.join(images_src, folder_name)
        dst_folder = os.path.join(images_dst, folder_name)

        if not os.path.isdir(src_folder):
            print(f"[WARNING] پوشه پیدا نشد: {src_folder}")
            continue

        os.makedirs(dst_folder, exist_ok=True)

        image_files = [
            f for f in sorted(os.listdir(src_folder))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"  {folder_name}: {len(image_files)} عکس اصلی ...")

        for fname in tqdm(image_files, desc=f"  {folder_name}"):
            src_path = os.path.join(src_folder, fname)
            base_name = fname.rsplit(".", 1)[0]

            try:
                img = Image.open(src_path).convert("RGB")

                for aug_name, aug_fn in selected_augs:
                    try:
                        aug_img  = aug_fn(img)
                        out_name = f"{base_name}_{aug_name}.jpg"
                        out_path = os.path.join(dst_folder, out_name)
                        aug_img.save(out_path, "JPEG", quality=92)
                        total_saved += 1
                    except Exception as e:
                        total_error += 1
                        continue

            except Exception as e:
                print(f"\n  [ERROR] {fname}: {e}")
                total_error += 1
                continue

        print(f"  [OK] {folder_name} تمام شد\n")

    print(f"\n{'='*60}")
    print(f"  [OK] تمام شد!")
    print(f"  عکس ذخیره شده : {total_saved:,}")
    print(f"  خطا           : {total_error}")
    print(f"  خروجی         : {dst_root}")
    print(f"{'='*60}\n")


def main():
    print("\nشروع augmentation دیتاست‌ها ...\n")

    augment_dataset(
        src_root=KINFACE1_ROOT,
        dst_root=KINFACE1_AUG_ROOT,
        n_copies=AUG_COPIES,
    )

    augment_dataset(
        src_root=KINFACE2_ROOT,
        dst_root=KINFACE2_AUG_ROOT,
        n_copies=AUG_COPIES,
    )

    print("\n[OK] همه دیتاست‌ها augment شدن!")
    print(f"  KinFaceW-I-Augmented  : {KINFACE1_AUG_ROOT}")
    print(f"  KinFaceW-II-Augmented : {KINFACE2_AUG_ROOT}")
    print("\nحالا train.py رو اجرا کن!\n")


if __name__ == "__main__":
    main()