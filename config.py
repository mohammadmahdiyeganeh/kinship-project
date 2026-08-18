import os

# ==========================================# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

KINFACE1_ROOT = os.path.join(BASE_DIR, "KinFaceW-I")
KINFACE2_ROOT = os.path.join(BASE_DIR, "KinFaceW-II")
KINFACE1_AUG_ROOT = os.path.join(BASE_DIR, "KinFaceW-I-Augmented")
KINFACE2_AUG_ROOT = os.path.join(BASE_DIR, "KinFaceW-II-Augmented")

# ============================================================================
# ============================================================================
CHECKPOINT_DIR  = "./checkpoints"
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")
LOG_DIR         = "./logs"

# ============================================================================
# 
# ============================================================================
CLASS_NAMES = {
    0: "No Relation",
    1: "Father - Son",
    2: "Father - Daughter",
    3: "Mother - Son",
    4: "Mother - Daughter",
}

CLASS_NAMES_FA = {
    0: "بدون رابطه",
    1: "پدر - پسر",
    2: "پدر - دختر",
    3: "مادر - پسر",
    4: "مادر - دختر",
}

FOLDER_TO_LABEL = {
    "father-son": 1,
    "father-dau": 2,
    "mother-son": 3,
    "mother-dau": 4,
}

FOLDER_TO_PREFIX = {
    "father-son": "fs",
    "father-dau": "fd",
    "mother-son": "ms",
    "mother-dau": "md",
}

CLASS_SHOW = {
    0: "[X]",
    1: "[Father-Son]",
    2: "[Father-Daughter]",
    3: "[Mother-Son]",
    4: "[Mother-Daughter]",
}

CLASS_COLORS = {
    0: "#FF6B6B",
    1: "#4ECDC4",
    2: "#45B7D1",
    3: "#96CEB4",
    4: "#FFEAA7",
}

# ============================================================================
# ============================================================================
IMAGE_SIZE = 160
MEAN = [0.5, 0.5, 0.5]
STD  = [0.5, 0.5, 0.5]

# ============================================================================
# ============================================================================
BATCH_SIZE            = 16
NUM_EPOCHS            = 40
LEARNING_RATE         = 1e-4
WEIGHT_DECAY          = 5e-4
BACKBONE_LR_FACTOR    = 0.1
VAL_SPLIT             = 0.15
SEED                  = 42
NUM_WORKERS           = 0
DROPOUT_RATE          = 0.5
UNFREEZE_EPOCH        = 8
PATIENCE              = 12
NUM_CLASSES           = 5
NEG_RATIO             = 1.0
TTA_STEPS             = 8
USE_AMP               = True
DISABLE_FULL_UNFREEZE = False

# ============================================================================
# (Augmentation)
# ============================================================================
AUG_COPIES     = 10
BLUR_PROB      = 0.3
NOISE_PROB     = 0.3
FLASH_PROB     = 0.2
GLASSES_PROB   = 0.3
MASK_PROB      = 0.2
LOW_LIGHT_PROB = 0.2
JPEG_PROB      = 0.3
OCCLUSION_PROB = 0.2