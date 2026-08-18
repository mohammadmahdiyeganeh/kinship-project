import io
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import torch
import torchvision.transforms as T

from config import (
    BLUR_PROB, NOISE_PROB, FLASH_PROB,
    GLASSES_PROB, MASK_PROB, LOW_LIGHT_PROB,
    JPEG_PROB, OCCLUSION_PROB,
    IMAGE_SIZE, MEAN, STD,
)


class RandomGaussianBlur:
    def __init__(self, prob=0.3, radius_range=(0.5, 3.0)):
        self.prob         = prob
        self.radius_range = radius_range

    def __call__(self, img):
        if random.random() < self.prob:
            radius = random.uniform(*self.radius_range)
            img    = img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img


class RandomGaussianNoise:
    def __init__(self, prob=0.3, std_range=(5, 25)):
        self.prob      = prob
        self.std_range = std_range

    def __call__(self, img):
        if random.random() < self.prob:
            arr   = np.array(img, dtype=np.float32)
            std   = random.uniform(*self.std_range)
            noise = np.random.normal(0, std, arr.shape)
            arr   = np.clip(arr + noise, 0, 255).astype(np.uint8)
            img   = Image.fromarray(arr)
        return img


class RandomFlashEffect:
    def __init__(self, prob=0.2):
        self.prob = prob

    def __call__(self, img):
        if random.random() < self.prob:
            arr       = np.array(img, dtype=np.float32)
            h, w      = arr.shape[:2]
            cx        = random.randint(w // 4, 3 * w // 4)
            cy        = random.randint(h // 4, 3 * h // 4)
            radius    = random.randint(min(h, w) // 6, min(h, w) // 3)
            intensity = random.uniform(0.4, 0.8)

            y_c, x_c = np.ogrid[:h, :w]
            dist      = np.sqrt((x_c - cx)**2 + (y_c - cy)**2)
            mask      = np.exp(-dist**2 / (2 * (radius / 2)**2))
            mask      = mask[:, :, np.newaxis]

            flash = np.ones_like(arr) * 255
            arr   = arr * (1 - intensity * mask) + flash * (intensity * mask)
            arr   = np.clip(arr, 0, 255).astype(np.uint8)
            img   = Image.fromarray(arr)
        return img


class RandomGlassesSimulation:
    def __init__(self, prob=0.3):
        self.prob = prob

    def __call__(self, img):
        if random.random() < self.prob:
            img  = img.copy()
            w, h = img.size

            eye_top    = int(h * 0.25)
            eye_bottom = int(h * 0.45)
            eye_left   = int(w * 0.10)
            eye_right  = int(w * 0.90)

            glasses_type = random.choice(["dark", "frame", "reflective"])

            if glasses_type == "dark":
                img_rgba = img.convert("RGBA")
                overlay  = Image.new("RGBA", img.size, (0, 0, 0, 0))
                draw_ov  = ImageDraw.Draw(overlay)
                alpha    = random.randint(150, 210)
                draw_ov.ellipse(
                    [eye_left, eye_top, w // 2 - 5, eye_bottom],
                    fill=(20, 20, 20, alpha),
                )
                draw_ov.ellipse(
                    [w // 2 + 5, eye_top, eye_right, eye_bottom],
                    fill=(20, 20, 20, alpha),
                )
                img = Image.alpha_composite(img_rgba, overlay).convert("RGB")

            elif glasses_type == "frame":
                draw = ImageDraw.Draw(img)
                lw   = max(2, int(h * 0.015))
                draw.rectangle(
                    [eye_left, eye_top, w // 2 - 5, eye_bottom],
                    outline=(40, 40, 40), width=lw,
                )
                draw.rectangle(
                    [w // 2 + 5, eye_top, eye_right, eye_bottom],
                    outline=(40, 40, 40), width=lw,
                )
                draw.line(
                    [w // 2 - 5, (eye_top + eye_bottom) // 2,
                     w // 2 + 5, (eye_top + eye_bottom) // 2],
                    fill=(40, 40, 40), width=lw,
                )

            elif glasses_type == "reflective":
                img_rgba = img.convert("RGBA")
                overlay  = Image.new("RGBA", img.size, (0, 0, 0, 0))
                draw_ov  = ImageDraw.Draw(overlay)
                alpha    = random.randint(100, 160)
                draw_ov.ellipse(
                    [eye_left, eye_top, w // 2 - 5, eye_bottom],
                    fill=(200, 200, 255, alpha),
                )
                draw_ov.ellipse(
                    [w // 2 + 5, eye_top, eye_right, eye_bottom],
                    fill=(200, 200, 255, alpha),
                )
                img = Image.alpha_composite(img_rgba, overlay).convert("RGB")

        return img


class RandomMaskSimulation:
    def __init__(self, prob=0.2):
        self.prob = prob

    def __call__(self, img):
        if random.random() < self.prob:
            w, h = img.size

            mask_top    = int(h * 0.45)
            mask_bottom = int(h * 0.95)
            mask_left   = int(w * 0.05)
            mask_right  = int(w * 0.95)

            mask_color = random.choice([
                (255, 255, 255),
                (200, 200, 200),
                (150, 200, 150),
                (100, 150, 200),
                (0,   0,   0  ),
            ])

            img_rgba = img.convert("RGBA")
            overlay  = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw_ov  = ImageDraw.Draw(overlay)
            alpha    = random.randint(200, 240)

            draw_ov.polygon(
                [
                    (mask_left,       mask_top),
                    (mask_right,      mask_top),
                    (mask_right - 10, mask_bottom),
                    (mask_left  + 10, mask_bottom),
                ],
                fill=(*mask_color, alpha),
            )
            img = Image.alpha_composite(img_rgba, overlay).convert("RGB")
        return img


class RandomLowLight:
    def __init__(self, prob=0.2, brightness_range=(0.2, 0.6)):
        self.prob             = prob
        self.brightness_range = brightness_range

    def __call__(self, img):
        if random.random() < self.prob:
            brightness = random.uniform(*self.brightness_range)
            img        = ImageEnhance.Brightness(img).enhance(brightness)
            contrast   = random.uniform(0.5, 0.8)
            img        = ImageEnhance.Contrast(img).enhance(contrast)
            arr        = np.array(img, dtype=np.float32)
            noise      = np.random.normal(0, 8, arr.shape)
            arr        = np.clip(arr + noise, 0, 255).astype(np.uint8)
            img        = Image.fromarray(arr)
        return img


class RandomJPEGCompression:
    def __init__(self, prob=0.3, quality_range=(10, 50)):
        self.prob          = prob
        self.quality_range = quality_range

    def __call__(self, img):
        if random.random() < self.prob:
            quality = random.randint(*self.quality_range)
            buffer  = io.BytesIO()
            img.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            img = Image.open(buffer).convert("RGB")
        return img


class RandomContrastChange:
    def __init__(self, prob=0.3, low_range=(0.3, 0.7), high_range=(1.5, 2.5)):
        self.prob       = prob
        self.low_range  = low_range
        self.high_range = high_range

    def __call__(self, img):
        if random.random() < self.prob:
            if random.random() < 0.5:
                factor = random.uniform(*self.low_range)
            else:
                factor = random.uniform(*self.high_range)
            img = ImageEnhance.Contrast(img).enhance(factor)
        return img


class RandomPartialOcclusion:
    def __init__(self, prob=0.2):
        self.prob = prob

    def __call__(self, img):
        if random.random() < self.prob:
            img  = img.copy()
            draw = ImageDraw.Draw(img)
            w, h = img.size

            n_occ = random.randint(1, 3)
            for _ in range(n_occ):
                ow    = random.randint(int(w * 0.1), int(w * 0.3))
                oh    = random.randint(int(h * 0.1), int(h * 0.3))
                ox    = random.randint(0, w - ow)
                oy    = random.randint(0, h - oh)
                color = (
                    random.randint(0, 100),
                    random.randint(0, 100),
                    random.randint(0, 100),
                )
                draw.rectangle([ox, oy, ox + ow, oy + oh], fill=color)
        return img

#shrayet sakht online
def get_robust_train_transform():
    return T.Compose([
        T.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        T.RandomCrop(IMAGE_SIZE),
        RandomGaussianBlur(prob=BLUR_PROB),
        RandomGaussianNoise(prob=NOISE_PROB),
        RandomJPEGCompression(prob=JPEG_PROB),
        RandomFlashEffect(prob=FLASH_PROB),
        RandomLowLight(prob=LOW_LIGHT_PROB),
        RandomContrastChange(prob=0.3),
        RandomGlassesSimulation(prob=GLASSES_PROB),
        RandomMaskSimulation(prob=MASK_PROB),
        RandomPartialOcclusion(prob=OCCLUSION_PROB),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2,
                      saturation=0.1, hue=0.05),
        T.RandomGrayscale(p=0.05),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05),
                       scale=(0.95, 1.05)),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD),
        T.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])


def get_robust_tta_transforms():
    return [
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.RandomHorizontalFlip(p=1.0),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.ColorJitter(brightness=0.2),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.ColorJitter(brightness=(0.6, 0.8)),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            RandomGaussianBlur(prob=1.0, radius_range=(0.5, 1.5)),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.ColorJitter(contrast=0.3),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.RandomHorizontalFlip(p=1.0),
            T.ColorJitter(brightness=0.15),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
        T.Compose([
            T.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]),
    ]


def detect_image_quality(img: Image.Image) -> dict:
    arr      = np.array(img.convert("RGB"), dtype=np.float32)
    warnings = []

    gray          = np.mean(arr, axis=2)
    kernel        = np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float32)
    from scipy.ndimage import convolve
    laplacian_var = float(convolve(gray, kernel).var())
    is_blurry     = laplacian_var < 50
    if is_blurry:
        warnings.append("WARNING: تصویر بلور است")

    mean_brightness = float(arr.mean())
    is_dark         = mean_brightness < 60
    if is_dark:
        warnings.append("WARNING: تصویر خیلی تاریک است")

    overexposed_ratio = float((arr > 240).mean())
    is_overexposed    = overexposed_ratio > 0.3
    if is_overexposed:
        warnings.append("WARNING: تصویر overexpose است (فلش یا نور زیاد)")

    w, h       = img.size
    has_low_res = (w < 100 or h < 100)
    if has_low_res:
        warnings.append(f"WARNING: رزولوشن پایین ({w}x{h})")

    quality_score = 100
    if is_blurry:       quality_score -= 30
    if is_dark:         quality_score -= 25
    if is_overexposed:  quality_score -= 25
    if has_low_res:     quality_score -= 20
    quality_score = max(0, quality_score)

    return {
        "is_blurry":       is_blurry,
        "is_dark":         is_dark,
        "is_overexposed":  is_overexposed,
        "has_low_res":     has_low_res,
        "quality_score":   quality_score,
        "warnings":        warnings,
    }