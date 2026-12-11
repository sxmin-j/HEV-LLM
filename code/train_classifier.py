"""
Domain-Specific DL Classifier - PlantVillage tomato, 10 classes.

Run order:
    1. python train_classifier.py --stage split     # build + seal the split
    2. python train_classifier.py --stage train     # fine-tune ResNet50
    3. python train_classifier.py --stage pilot     # 100-image pilot + DL predictions

The test split is written once in stage 1 and never read until the final
experiments. Stages 2 and 3 touch train/val only.
"""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

SEED = 42
DATA_ROOT = Path("/content/data")        # folder holding the Tomato___* class dirs
OUT_DIR = Path("/content/outputs")
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 6
LR = 1e-4
PILOT_PER_CLASS = 10

# PlantVillage directory name -> label used in the paper
CLASS_MAP = {
    "Tomato___Bacterial_spot": "Bacterial Spot",
    "Tomato___Early_blight": "Early Blight",
    "Tomato___Late_blight": "Late Blight",
    "Tomato___Leaf_Mold": "Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato___Target_Spot": "Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato___healthy": "Healthy",
}
CLASSES = sorted(CLASS_MAP.values())
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Stage 1: split
# --------------------------------------------------------------------------

def find_class_dirs():
    """Locate the ten tomato class directories, wherever they sit under DATA_ROOT."""
    found = {}
    for d in DATA_ROOT.rglob("Tomato___*"):
        if d.is_dir() and d.name in CLASS_MAP:
            found[d.name] = d
    missing = set(CLASS_MAP) - set(found)
    if missing:
        raise SystemExit(
            "Missing class directories:\n  " + "\n  ".join(sorted(missing))
            + f"\n\nSearched under {DATA_ROOT}. Check the archive layout "
              "(use the 'color' version, not grayscale/segmented)."
        )
    return found


def build_split():
    """Stratified 70/15/15. Written to CSV so the partition is fixed for good."""
    seed_everything()
    rows = []
    for dirname, path in find_class_dirs().items():
        label = CLASS_MAP[dirname]
        for img in sorted(path.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"filepath": str(img), "label": label})

    df = pd.DataFrame(rows)
    print(f"Found {len(df)} images across {df.label.nunique()} classes.\n")

    counts = df.label.value_counts().reindex(CLASSES)
    print("Class distribution (compare against Table 1):")
    print(counts.to_string())
    print(f"{'Total':<32}{len(df)}\n")

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df.label, random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df.label, random_state=SEED
    )
    split_df = pd.concat([
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ]).sort_values(["split", "label"]).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_path = OUT_DIR / "split.csv"
    if split_path.exists():
        raise SystemExit(
            f"{split_path} already exists. Refusing to overwrite a sealed split. "
            "Delete it by hand if you really mean to re-partition."
        )
    split_df.to_csv(split_path, index=False)

    # Per-class split table -> Table 1 (Section 2.3.1)
    table = split_df.pivot_table(
        index="label", columns="split", aggfunc="size", fill_value=0
    ).reindex(CLASSES)[["train", "val", "test"]]
    table["total"] = table.sum(axis=1)
    table.loc["Total"] = table.sum()
    table.to_csv(OUT_DIR / "split_table.csv")

    print("Per-class split (Table 1):")
    print(table.to_string())
    print(f"\nWrote {split_path} and {OUT_DIR / 'split_table.csv'}")
    print("The test split is now sealed. Do not read it until final experiments.")


# --------------------------------------------------------------------------
# Dataset + transforms
# --------------------------------------------------------------------------

class LeafDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row.filepath).convert("RGB")
        return self.transform(img), CLASS_TO_IDX[row.label]


NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    NORM,
])

EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    NORM,
])


def load_split(which):
    df = pd.read_csv(OUT_DIR / "split.csv")
    return df[df.split == which].reset_index(drop=True)


def build_model():
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


# --------------------------------------------------------------------------
# Stage 2: train
# --------------------------------------------------------------------------

def evaluate(model, loader, dev):
    model.eval()
    preds, trues, confs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                probs = torch.softmax(model(x).float(), dim=1)
            conf, pred = probs.max(dim=1)
            preds += pred.cpu().tolist()
            trues += y.tolist()
            confs += conf.cpu().tolist()
    return np.array(trues), np.array(preds), np.array(confs)


def train():
    seed_everything()
    dev = device()
    print(f"Device: {dev}")
    if dev.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}  (record for reproducibility)")

    train_df, val_df = load_split("train"), load_split("val")
    print(f"train={len(train_df)}  val={len(val_df)}")

    train_loader = DataLoader(
        LeafDataset(train_df, TRAIN_TF), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=2, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        LeafDataset(val_df, EVAL_TF), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True,
    )

    # Class weighting: applied to the training loss only. Val/test keep the
    # natural distribution so the reported numbers stay interpretable.
    counts = Counter(train_df.label)
    weights = torch.tensor(
        [len(train_df) / (len(CLASSES) * counts[c]) for c in CLASSES],
        dtype=torch.float, device=dev,
    )
    print("\nClass weights (training loss only):")
    for c, w in zip(CLASSES, weights.tolist()):
        print(f"  {c:<32}{w:.3f}")

    model = build_model().to(dev)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best_f1, history = 0.0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()

        trues, preds, _ = evaluate(model, val_loader, dev)
        acc = (trues == preds).mean()
        macro_f1 = f1_score(trues, preds, average="macro")
        history.append({"epoch": epoch, "train_loss": running / seen,
                        "val_acc": acc, "val_macro_f1": macro_f1})
        print(f"epoch {epoch}/{EPOCHS}  loss {running/seen:.4f}  "
              f"val_acc {acc:.4f}  val_macro_f1 {macro_f1:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), OUT_DIR / "classifier.pt")

    pd.DataFrame(history).to_csv(OUT_DIR / "train_history.csv", index=False)

    model.load_state_dict(torch.load(OUT_DIR / "classifier.pt"))
    trues, preds, _ = evaluate(model, val_loader, dev)
    print(f"\nBest val macro-F1: {best_f1:.4f}\n")
    print(classification_report(trues, preds, target_names=CLASSES, digits=3))

    cm = pd.DataFrame(confusion_matrix(trues, preds), index=CLASSES, columns=CLASSES)
    cm.to_csv(OUT_DIR / "val_confusion_matrix.csv")
    print("Confusion matrix -> outputs/val_confusion_matrix.csv")
    print("Look at Early Blight / Late Blight / Septoria: overlap there is "
          "evidence of visually similar disease classes.")


# --------------------------------------------------------------------------
# Stage 3: pilot
# --------------------------------------------------------------------------

def pilot():
    seed_everything()
    dev = device()
    val_df = load_split("val")

    sample = pd.concat([
        g.sample(min(PILOT_PER_CLASS, len(g)), random_state=SEED)
        for _, g in val_df.groupby("label")
    ]).sort_values("label").reset_index(drop=True)
    print(f"Pilot subset: {len(sample)} images, "
          f"{PILOT_PER_CLASS} per class, drawn from validation.")

    model = build_model().to(dev)
    model.load_state_dict(torch.load(OUT_DIR / "classifier.pt", map_location=dev))

    loader = DataLoader(LeafDataset(sample, EVAL_TF), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2)
    trues, preds, confs = evaluate(model, loader, dev)

    sample["dl_pred"] = [CLASSES[i] for i in preds]
    sample["dl_confidence"] = confs.round(4)
    sample["dl_correct"] = sample.label == sample.dl_pred

    # Stable ids so the LLM run can be joined back onto this table.
    sample.insert(0, "image_id", [f"img_{i:03d}" for i in range(len(sample))])

    pilot_dir = OUT_DIR / "pilot_images"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    for _, r in sample.iterrows():
        shutil.copy(r.filepath, pilot_dir / f"{r.image_id}{Path(r.filepath).suffix}")

    sample.to_csv(OUT_DIR / "pilot_dl.csv", index=False)

    print(f"\nDL accuracy on pilot: {sample.dl_correct.mean():.3f}")
    print("Per-class:")
    print(sample.groupby("label").dl_correct.mean().round(3).to_string())
    print(f"\nWrote outputs/pilot_dl.csv and {len(sample)} images to "
          f"outputs/pilot_images/")
    print("Next: run the same images through the LLM, join on image_id, "
          "then compute the disagreement numbers.")

    with open(OUT_DIR / "classes.json", "w") as f:
        json.dump(CLASSES, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["split", "train", "pilot"])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    {"split": build_split, "train": train, "pilot": pilot}[args.stage]()
