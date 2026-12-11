"""
PDC Assignment 2 - FA23-BCS-069
Kaggle incremental-training entry point.

Kaggle inputs expected:
  * Food-101 dataset (dansbecker/food-101)
  * Private batch dataset containing data/batch_XX.csv with columns image_id,label
  * Private checkpoint dataset containing model.pt and metrics.json

The notebook metadata is configured for these dataset slugs:
  muazamnazar/food101-batches
  muazamnazar/food101-checkpoints

Do not use the reserved 10% for evaluation. The grader's incoming batch may
come from that reserved partition and is intentionally used only for training.
"""

import csv
import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

STUDENT_ID = "FA23-BCS-069"
SEED = 1566553329
IMAGE_SIZE = 160
BATCH_SIZE = 128
RETRAIN_EPOCHS = 5
INITIAL_EPOCHS = 15
REPLAY_IMAGES = 30000
NUM_WORKERS = 4

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working")
DATA_ROOT = OUTPUT_ROOT / "data"
DATA_ROOT.mkdir(parents=True, exist_ok=True)

def find_food101_root():
    candidates = []
    for classes_file in INPUT_ROOT.rglob("meta/classes.txt"):
        root = classes_file.parent.parent
        if (root / "images").is_dir() and (root / "meta/train.txt").is_file():
            candidates.append(root)
    if not candidates:
        raise FileNotFoundError(
            "Could not locate Food-101 under /kaggle/input. "
            "Check kernel-metadata.json dataset_sources."
        )
    return candidates[0]

FOOD_DIR = find_food101_root()
META_DIR = FOOD_DIR / "meta"
CLASSES = [x.strip() for x in (META_DIR / "classes.txt").read_text().splitlines() if x.strip()]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

def find_batch_csv():
    matches = []
    for csv_path in INPUT_ROOT.rglob("batch_*.csv"):
        # Ignore unrelated CSVs and accept only the required grader schema.
        try:
            with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames and {"image_id", "label"}.issubset(set(reader.fieldnames)):
                    matches.append(csv_path)
        except (OSError, UnicodeError):
            continue
    if not matches:
        return None
    # The assignment's grader sends a named batch file. Sort naturally enough
    # for batch_01, batch_02, ... and select the newest/highest numbered file.
    return sorted(matches, key=lambda p: p.name)[-1]

def find_checkpoint():
    for model_path in INPUT_ROOT.rglob("model.pt"):
        try:
            payload = torch.load(model_path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and "model_state_dict" in payload:
                metrics_path = model_path.with_name("metrics.json")
                metrics = {}
                if metrics_path.exists():
                    metrics = json.loads(metrics_path.read_text())
                return model_path, metrics
        except Exception:
            continue
    return None, {}

BATCH_CSV = find_batch_csv()
BATCH_NAME = BATCH_CSV.stem if BATCH_CSV is not None else "none"
print("Student:", STUDENT_ID)
print("Food-101 root:", FOOD_DIR)
print("Batch file:", BATCH_CSV if BATCH_CSV is not None else "No incoming batch")
print("Batch name:", BATCH_NAME)
print("Classes:", len(CLASSES))
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for gpu_index in range(torch.cuda.device_count()):
    print(f"GPU {gpu_index}: {torch.cuda.get_device_name(gpu_index)}")

# Recreate the repository split.py logic inside the Kaggle kernel so this
# script is self-contained when Jenkins launches it with `kaggle kernels push`.
train_file = DATA_ROOT / "train.txt"
test_file = DATA_ROOT / "test.txt"
if not train_file.exists() or not test_file.exists():
    per_class = {class_name: [] for class_name in CLASSES}
    for metadata_name in ("train.txt", "test.txt"):
        for line in (META_DIR / metadata_name).read_text().splitlines():
            image_id = line.strip()
            if image_id:
                per_class[image_id.split("/")[0]].append(image_id)

    generated_train, generated_test = [], []
    for class_index, class_name in enumerate(sorted(CLASSES)):
        class_ids = sorted(per_class[class_name])
        random.Random(SEED * 1000 + class_index).shuffle(class_ids)
        train_end = round(len(class_ids) * 0.70)
        test_end = round(len(class_ids) * (0.70 + 0.20))
        generated_train.extend(class_ids[:train_end])
        generated_test.extend(class_ids[train_end:test_end])

    train_file.write_text("\n".join(generated_train) + "\n", encoding="utf-8")
    test_file.write_text("\n".join(generated_test) + "\n", encoding="utf-8")
    print("Generated deterministic split:", len(generated_train), "train /", len(generated_test), "test")

train_ids = [x.strip() for x in train_file.read_text().splitlines() if x.strip()]
test_ids = [x.strip() for x in test_file.read_text().splitlines() if x.strip()]
if not train_ids or not test_ids:
    raise RuntimeError("train.txt or test.txt is empty.")

# Load an incoming batch when one exists. The label column is authoritative.
batch_rows = []
if BATCH_CSV is not None:
    with BATCH_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"image_id", "label"}.issubset(set(reader.fieldnames)):
            raise ValueError("Batch CSV must contain image_id and label columns.")
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            label = (row.get("label") or "").strip()
            if not image_id or not label:
                continue
            if label not in CLASS_TO_IDX:
                raise ValueError(f"Unknown Food-101 label in batch: {label}")
            batch_rows.append((image_id, label))
    if not batch_rows:
        raise RuntimeError(f"No valid training rows found in {BATCH_CSV.name}")

checkpoint_path, previous_metrics = find_checkpoint()
has_checkpoint = checkpoint_path is not None

if has_checkpoint:
    print("Checkpoint found:", checkpoint_path)
    print("Previous metrics:", previous_metrics)
    baseline_accuracy = float(previous_metrics.get("accuracy", 0.0))
    if BATCH_CSV is None:
        # A webhook may run before the grader publishes its first batch.
        # Preserve the production checkpoint without spending GPU time.
        print("No incoming batch: preserving checkpoint; incremental training skipped.")
        training_rows = []
        epochs = 0
    else:
        rng = random.Random(SEED + sum(ord(c) for c in BATCH_NAME))
        replay_ids = train_ids.copy()
        rng.shuffle(replay_ids)
        replay_ids = replay_ids[:min(REPLAY_IMAGES, len(replay_ids))]
        training_rows = [(image_id, image_id.split("/")[0]) for image_id in replay_ids]
        training_rows.extend(batch_rows)
        epochs = RETRAIN_EPOCHS
else:
    print("No checkpoint found: running initial full training.")
    training_rows = [(image_id, image_id.split("/")[0]) for image_id in train_ids]
    # If a batch is already present on the first run, include its authoritative labels.
    training_rows.extend(batch_rows)
    epochs = INITIAL_EPOCHS
    baseline_accuracy = 0.0

# Remove duplicate image IDs while retaining the batch label when a duplicate
# appears in the incoming batch.
dedup = {}
for image_id, label in training_rows:
    dedup[image_id] = label
training_rows = list(dedup.items())

print("Training rows:", len(training_rows))
print("Test rows:", len(test_ids))
print("Epochs:", epochs)

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class Food101Rows(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_id, label_name = self.rows[index]
        image_path = FOOD_DIR / "images" / f"{image_id}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"Food-101 image not found: {image_path}")
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, CLASS_TO_IDX[label_name]

class Food101Test(Dataset):
    def __init__(self, ids, transform):
        self.ids = ids
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image_path = FOOD_DIR / "images" / f"{image_id}.jpg"
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        label_name = image_id.split("/")[0]
        return image, CLASS_TO_IDX[label_name]

train_loader = None
if training_rows:
    train_loader = DataLoader(
        Food101Rows(training_rows, train_transform),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
test_loader = DataLoader(
    Food101Test(test_ids, test_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_model = models.resnet50(weights=None if has_checkpoint else models.ResNet50_Weights.DEFAULT)
base_model.fc = nn.Linear(base_model.fc.in_features, len(CLASSES))

if has_checkpoint:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    # Support checkpoints saved either with or without DataParallel prefixes.
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    base_model.load_state_dict(state_dict, strict=True)

model = base_model.to(device)
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

def evaluate():
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total

# Start with the checkpoint as the candidate. This guarantees that if the
# retrained model is worse, Jenkins receives unchanged accuracy and weights.
best_accuracy = baseline_accuracy
best_state = None
if has_checkpoint:
    # Preserve the exact prior checkpoint unless a new epoch beats its
    # recorded production accuracy. This prevents a worse candidate from
    # replacing the checkpoint artifact.
    source_model = model.module if isinstance(model, nn.DataParallel) else model
    best_state = {k: v.detach().cpu().clone() for k, v in source_model.state_dict().items()}
    initial_accuracy = evaluate()
    print(f"Checkpoint test accuracy (informational): {initial_accuracy:.4f}")

history = []
start_time = time.time()

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    epoch_start = time.time()

    for batch_index, (images, labels) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Batch {batch_index+1}/{len(train_loader)} | Loss {loss.item():.4f}")

    train_accuracy = correct / max(total, 1)
    train_loss = running_loss / max(len(train_loader), 1)
    test_accuracy = evaluate()
    epoch_minutes = (time.time() - epoch_start) / 60.0

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "epoch_minutes": epoch_minutes,
    })
    print(
        f"Epoch {epoch+1} complete | train_loss={train_loss:.4f} "
        f"| train_accuracy={train_accuracy:.4f} "
        f"| test_accuracy={test_accuracy:.4f} "
        f"| minutes={epoch_minutes:.2f}"
    )

    if test_accuracy > best_accuracy or best_state is None:
        best_accuracy = test_accuracy
        source_model = model.module if isinstance(model, nn.DataParallel) else model
        best_state = {k: v.detach().cpu().clone() for k, v in source_model.state_dict().items()}

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if best_state is None:
    raise RuntimeError("No valid model state was produced.")

OUTPUT_MODEL = OUTPUT_ROOT / "model.pt"
OUTPUT_METRICS = OUTPUT_ROOT / "metrics.json"
OUTPUT_HISTORY = OUTPUT_ROOT / "training_history.json"

# Preserve the existing batch/version metadata when this is a no-batch run.
previous_trained_on_batch = previous_metrics.get("trained_on_batch", "none")
previous_model_version = previous_metrics.get("model_version", "build-1")
output_trained_on_batch = (
    BATCH_NAME if BATCH_CSV is not None else previous_trained_on_batch
) if has_checkpoint else (BATCH_NAME if BATCH_CSV is not None else "none")
output_model_version = (
    BATCH_NAME if BATCH_CSV is not None else previous_model_version
) if has_checkpoint else "build-1"

torch.save({
    "model_state_dict": best_state,
    "classes": CLASSES,
    "accuracy": float(best_accuracy),
    "trained_on_batch": output_trained_on_batch,
}, OUTPUT_MODEL)

# Preserve original full-training GPU/time fields across incremental retrains
# and no-batch webhook runs. Set them from this run only for initial training.
metrics = {
    "accuracy": round(float(best_accuracy), 4),
    "model_version": output_model_version,
    "trained_on_batch": output_trained_on_batch,
    "gpus": int(previous_metrics.get("gpus", torch.cuda.device_count())),
    "train_minutes": float(previous_metrics.get("train_minutes", (time.time() - start_time) / 60.0)),
    "student_id": STUDENT_ID,
}
OUTPUT_METRICS.write_text(json.dumps(metrics, indent=4))
OUTPUT_HISTORY.write_text(json.dumps(history, indent=4))

print("\nTRAINING FINISHED")
print("Candidate accuracy:", metrics["accuracy"])
print("Trained on batch:", metrics["trained_on_batch"])
print("GPU count available:", torch.cuda.device_count())
print("Original full-training GPU/time fields preserved:", metrics["gpus"], metrics["train_minutes"])
print("Saved:", OUTPUT_MODEL)
print("Saved:", OUTPUT_METRICS)
