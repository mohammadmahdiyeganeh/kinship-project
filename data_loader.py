import os
import random
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from config import (
    KINFACE1_ROOT, KINFACE2_ROOT,
    KINFACE1_AUG_ROOT, KINFACE2_AUG_ROOT,
    FOLDER_TO_LABEL, IMAGE_SIZE, MEAN, STD,
    VAL_SPLIT, SEED, BATCH_SIZE, NUM_WORKERS, NEG_RATIO,
)
from robust_augmentation import (
    get_robust_train_transform,
    get_robust_tta_transforms,
)


def _extract_pair_id(path: str, source_tag: str = None) -> str:
    basename = os.path.basename(path)
    base     = basename.rsplit(".", 1)[0]
    parts    = base.split("_")

    if source_tag is None:
        source_tag = "kfw2" if "KinFaceW-II" in path else "kfw1"

    if len(parts) >= 2:
        prefix = parts[0]
        num    = parts[1]
        return f"{source_tag}_{prefix}_{num}"
    return None


def _scan_dataset(root: str, source_tag: str = "kfw1") -> List[Tuple[str, str, int]]:
    pairs      = []
    images_dir = os.path.join(root, "images")

    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"پوشه 'images' در {root} پیدا نشد!\n"
            f"مسیر رو در config.py چک کن."
        )

    for folder_name, label in FOLDER_TO_LABEL.items():
        folder_path = os.path.join(images_dir, folder_name)
        if not os.path.isdir(folder_path):
            print(f"[WARNING] پوشه پیدا نشد: {folder_path}")
            continue

        pair_dict: Dict[Tuple[str, str, str], Dict[str, str]] = {}

        for fname in sorted(os.listdir(folder_path)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            base      = fname.rsplit(".", 1)[0]
            parts     = base.split("_")
            full_path = os.path.join(folder_path, fname)

            if len(parts) < 3:
                continue

            pair_id  = parts[1]
            which    = parts[2]
            aug_name = "_".join(parts[3:]) if len(parts) > 3 else "original"

            key = (source_tag, pair_id, aug_name)
            if key not in pair_dict:
                pair_dict[key] = {}
            pair_dict[key][which] = full_path

        for key, members in pair_dict.items():
            if "1" in members and "2" in members:
                pairs.append((members["1"], members["2"], label))

    return pairs


def _generate_hard_negatives(
    positive_pairs: List[Tuple[str, str, int]],
    ratio: float = NEG_RATIO,
    seed: int    = SEED,
) -> List[Tuple[str, str, int]]:
    rng = random.Random(seed)

    by_relation: Dict[int, List[Tuple[str, str]]] = {}
    for p, c, label in positive_pairs:
        by_relation.setdefault(label, []).append((p, c))

    positive_set = {(p, c) for p, c, _ in positive_pairs}
    n_neg        = int(len(positive_pairs) * ratio)
    negatives    = []
    attempts     = 0
    max_attempts = n_neg * 50

    while len(negatives) < n_neg and attempts < max_attempts:
        attempts     += 1
        relation      = rng.choice(list(by_relation.keys()))
        pairs_of_type = by_relation[relation]
        if len(pairs_of_type) < 2:
            continue

        p_entry    = rng.choice(pairs_of_type)
        c_entry    = rng.choice(pairs_of_type)
        parent_img = p_entry[0]
        child_img  = c_entry[1]

        if (parent_img, child_img) in positive_set:
            continue
        if parent_img == child_img:
            continue
        if (parent_img, child_img) in {(a, b) for a, b, _ in negatives}:
            continue

        negatives.append((parent_img, child_img, 0))

    if len(negatives) < n_neg:
        all_parents  = [p for p, c, _ in positive_pairs]
        all_children = [c for p, c, _ in positive_pairs]
        while len(negatives) < n_neg and attempts < max_attempts * 2:
            attempts += 1
            p_img     = rng.choice(all_parents)
            c_img     = rng.choice(all_children)
            if (p_img, c_img) in positive_set:
                continue
            if p_img == c_img:
                continue
            if (p_img, c_img) in {(a, b) for a, b, _ in negatives}:
                continue
            negatives.append((p_img, c_img, 0))

    return negatives

#data leak
def build_pairs(
    kinface1_root: str  = None,
    kinface2_root: str  = None,
    use_augmented: bool = True,
    val_split: float    = VAL_SPLIT,
    seed: int           = SEED,
    neg_ratio: float    = NEG_RATIO,
) -> Tuple[List, List, List]:
    k1_root = kinface1_root or KINFACE1_ROOT
    k2_root = kinface2_root or KINFACE2_ROOT

    print("[data_loader] اسکن KinFaceW-I (اصلی) ...")
    pos1_original = _scan_dataset(k1_root, source_tag="kfw1")
    print(f"  {len(pos1_original)} جفت اصلی از KFW-I")

    print("[data_loader] اسکن KinFaceW-II (اصلی) ...")
    pos2_original = _scan_dataset(k2_root, source_tag="kfw2")
    print(f"  {len(pos2_original)} جفت اصلی از KFW-II")

    all_pos_original = pos1_original + pos2_original
    print(f"  جمع کل: {len(all_pos_original)} جفت اصلی\n")

    labels_all = [label for _, _, label in all_pos_original]

    train_ids, rest_ids = train_test_split(
        range(len(all_pos_original)),
        test_size=0.20,
        random_state=seed,
        stratify=labels_all,
    )

    rest_labels = [labels_all[i] for i in rest_ids]
    val_ids_local, test_ids_local = train_test_split(
        range(len(rest_ids)),
        test_size=0.50,
        random_state=seed,
        stratify=rest_labels,
    )
    val_ids  = [rest_ids[i] for i in val_ids_local]
    test_ids = [rest_ids[i] for i in test_ids_local]

    train_pos_orig = [all_pos_original[i] for i in train_ids]
    val_pos        = [all_pos_original[i] for i in val_ids]
    test_pos       = [all_pos_original[i] for i in test_ids]

    print(f"  Split: Train={len(train_pos_orig)} | Val={len(val_pos)} | Test={len(test_pos)}")
    #id aks
    val_test_pair_ids = set()
    for p, c, _ in val_pos + test_pos:
        pid = _extract_pair_id(p)
        if pid:
            val_test_pair_ids.add(pid)

    print(f"  Val+Test pair_ids: {len(val_test_pair_ids)} عدد (فیلتر از augmented)\n")

    train_pos = []

    k1_aug_exists = os.path.isdir(
        os.path.join(KINFACE1_AUG_ROOT, "images")
    )
    if use_augmented and k1_aug_exists:
        print("[data_loader] اسکن KinFaceW-I-Augmented ...")
        pos1_aug_all = _scan_dataset(KINFACE1_AUG_ROOT, source_tag="kfw1")
        print(f"  {len(pos1_aug_all)} جفت (قبل از فیلتر)")

        before = len(train_pos)
        skipped = 0
        for p, c, label in pos1_aug_all:
            pid = _extract_pair_id(p, source_tag="kfw1")
            if pid in val_test_pair_ids:
                skipped += 1 #gelogiri az taghalob
                continue
            train_pos.append((p, c, label))
        added = len(train_pos) - before
        print(f"  {added} جفت از KFW-I اضافه شد ({skipped} حذف)\n")

    k2_aug_exists = os.path.isdir(
        os.path.join(KINFACE2_AUG_ROOT, "images")
    )
    if use_augmented and k2_aug_exists:
        print("[data_loader] اسکن KinFaceW-II-Augmented ...")
        pos2_aug_all = _scan_dataset(KINFACE2_AUG_ROOT, source_tag="kfw2")
        print(f"  {len(pos2_aug_all)} جفت (قبل از فیلتر)")

        before = len(train_pos)
        skipped = 0
        for p, c, label in pos2_aug_all:
            pid = _extract_pair_id(p, source_tag="kfw2")
            if pid in val_test_pair_ids:
                skipped += 1
                continue
            train_pos.append((p, c, label))
        added = len(train_pos) - before
        print(f"  {added} جفت از KFW-II اضافه شد ({skipped} حذف)\n")

    if not train_pos:
        train_pos = train_pos_orig
        print(f"  Fallback: {len(train_pos)} جفت اصلی\n")

    print("[data_loader] ساخت Hard Negatives ...")
    train_neg = _generate_hard_negatives(
        train_pos, ratio=neg_ratio, seed=seed
    )
    val_neg = _generate_hard_negatives(
        val_pos, ratio=neg_ratio, seed=seed + 1
    )
    test_neg = _generate_hard_negatives(
        test_pos, ratio=neg_ratio, seed=seed + 2
    )

    rng = random.Random(seed)

    train_pairs = train_pos + train_neg
    rng.shuffle(train_pairs)

    val_pairs = val_pos + val_neg
    rng.shuffle(val_pairs)

    test_pairs = test_pos + test_neg
    rng.shuffle(test_pairs)

    print(
        f"\n  ═══════════════════════════════════════\n"
        f"  Train : {len(train_pairs):,} جفت "
        f"({len(train_pos):,} مثبت + {len(train_neg):,} منفی)\n"
        f"  Val   : {len(val_pairs):,} جفت "
        f"({len(val_pos):,} مثبت + {len(val_neg):,} منفی)\n"
        f"  Test  : {len(test_pairs):,} جفت "
        f"({len(test_pos):,} مثبت + {len(test_neg):,} منفی)\n"
        f"  ═══════════════════════════════════════\n"
    )

    return train_pairs, val_pairs, test_pairs


def get_transforms(train: bool = True) -> T.Compose:
    if train:
        return get_robust_train_transform()
    else:
        return T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ])


def get_tta_transforms():
    return get_robust_tta_transforms()


class KinshipDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        transform=None
    ):
        self.pairs     = pairs
        self.transform = transform or get_transforms(train=False)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img1_path, img2_path, label = self.pairs[idx]

        try:
            img1 = Image.open(img1_path).convert("RGB")
            img2 = Image.open(img2_path).convert("RGB")
        except Exception as e:
            print(f"[WARNING] خطا در لود عکس: {e}")
            img1 = Image.new("RGB", (224, 224), (0, 0, 0))
            img2 = Image.new("RGB", (224, 224), (0, 0, 0))

        img1 = self.transform(img1)
        img2 = self.transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.long)


def get_dataloaders(
    batch_size:    int   = BATCH_SIZE,
    num_workers:   int   = NUM_WORKERS,
    val_split:     float = VAL_SPLIT,
    seed:          int   = SEED,
    neg_ratio:     float = NEG_RATIO,
    use_augmented: bool  = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_pairs, val_pairs, test_pairs = build_pairs(
        use_augmented=use_augmented,
        val_split=val_split,
        seed=seed,
        neg_ratio=neg_ratio,
    )

    train_transform = T.Compose([
        T.Resize((IMAGE_SIZE + 16, IMAGE_SIZE + 16)),
        T.RandomCrop(IMAGE_SIZE),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.1,
            hue=0.05
        ),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD),
    ])

    val_transform = get_transforms(train=False)

    train_ds = KinshipDataset(train_pairs, transform=train_transform)
    val_ds   = KinshipDataset(val_pairs,   transform=val_transform)
    test_ds  = KinshipDataset(test_pairs,  transform=val_transform)

    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )

    return train_loader, val_loader, test_loader