import os
from pathlib import Path

# Base project paths
BASE_DIR = Path(__file__).resolve().parent

# Keep model weights cache on project drive (avoids filling C: drive)
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".cache" / "hf"))
os.environ.setdefault("TORCH_HOME", str(BASE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
PHOTOS_DIR = BASE_DIR / "Photos"
ANNOTATIONS_DIR = BASE_DIR / "Annotations"
BRACOL_DIR = BASE_DIR / "BRACOL" / "leaf"
LABELS_CSV = BASE_DIR / "labels.csv"
SPLITS_CSV = BASE_DIR / "dataset_splits.csv"
RESIZED_CACHE_DIR = BASE_DIR / ".cache" / "images_256"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
BEST_MODEL_PATH = MODELS_DIR / "best_efficientnet_b0.pth"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
HISTORY_JSON = OUTPUTS_DIR / "training_history.json"

# Dataset & label mapping configuration
USE_BRACOL = True             # Merge BRACOL multi-label dataset if BRACOL/leaf/dataset.csv exists
CACHE_RESIZED_IMAGES = True   # Cache 256x256 JPEG (quality=95) copies to speed up training ~5-8x
CACHE_IMAGE_SIZE = 256
INCLUDE_MITE = False          # Default: exclude red_spider_mite to focus on labels in labels.csv
SPLIT_RUST_LEVEL_1 = False    # True: rust_level_1 -> S_pale_yellow_spots; False: rust_level_1..4 -> S_orange_powder_spots

# Dataset split configuration (70% Train / 15% Val / 15% Test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Model & training hyperparameters (tuned for NVIDIA RTX 4060 8GB VRAM)
MODEL_NAME = "efficientnet_b0"
TASK_MODE = "multilabel"      # Options: "singlelabel" (CrossEntropyLoss) | "multilabel" (BCEWithLogitsLoss)
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
PIN_MEMORY = True
EPOCHS = 25
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
DEFAULT_THRESHOLD = 0.5

# ImageNet normalization constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
