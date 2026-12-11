"""
Premise verifier method comparison.

    python premise_compare.py --stage features    # cache backbone features once
    python premise_compare.py --stage oneclass    # PaDiM / Mahalanobis / kNN / PatchCore
    python premise_compare.py --stage supervised  # binary Healthy-vs-abnormal baseline
    python premise_compare.py --stage table       # print the comparison table

Every method is fitted on TRAIN and evaluated on VALIDATION. The held-out
test split is never opened. Method selection therefore uses validation only.

One-class methods see Healthy training images alone; the supervised baseline
sees binary labels. All of them have their decision threshold calibrated on
the labelled validation split by maximising balanced accuracy, so the numbers
are directly comparable.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    Wide_ResNet50_2_Weights,
    efficientnet_b0,
    EfficientNet_B0_Weights,
    wide_resnet50_2,
)

OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")
CMP_DIR = OUT_DIR / "premise_compare"

SEED = 42
LAYERS = ("layer2", "layer3")     # best PaDiM setting found so far
N_FEATURES = 550
EPSILON = 0.01
IMG_SIZE, RESIZE = 224, 256
BATCH_SIZE = 16
NORMAL_CLASS = "Healthy"
KNN_K = 5
CORESET_N = 10000

TF = transforms.Compose([
    transforms.Resize(RESIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split(which):
    if which == "test":
        raise SystemExit("The held-out test split must not be read here.")
    df = pd.read_csv(OUT_DIR / "split.csv")
    return df[df.split == which].reset_index(drop=True)


class ImageSet(Dataset):
    def __init__(self, df, with_label=False):
        self.df = df.reset_index(drop=True)
        self.with_label = with_label

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = TF(Image.open(row.filepath).convert("RGB"))
        if self.with_label:
            return x, int(row.label != NORMAL_CLASS)   # 1 = abnormal
        return x, i


class Backbone(nn.Module):
    """Frozen WideResNet50-2 exposing the chosen residual stages."""

    def __init__(self):
        super().__init__()
        self.net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.taps = {}
        for name in LAYERS:
            getattr(self.net, name).register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(_m, _i, out):
            self.taps[name] = out
        return fn

    @torch.no_grad()
    def forward(self, x):
        self.taps.clear()
        self.net(x)
        ref = self.taps[LAYERS[0]]
        h, w = ref.shape[-2:]
        feats = [ref] + [
            F.interpolate(self.taps[n], size=(h, w), mode="nearest")
            for n in LAYERS[1:]
        ]
        return torch.cat(feats, dim=1)


# ---------------------------------------------------------------- features

def cache_features():
    torch.manual_seed(SEED)
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()
    backbone = Backbone().to(dev)

    rng = np.random.default_rng(SEED)
    total_ch = 512 + 1024
    idx = np.sort(rng.choice(total_ch, N_FEATURES, replace=False))
    idx_t = torch.from_numpy(idx).to(dev)
    np.save(CMP_DIR / "channel_idx.npy", idx)

    train = load_split("train")
    normal = train[train.label == NORMAL_CLASS].reset_index(drop=True)
    val = load_split("val")

    for name, df in (("healthy_train", normal), ("val", val)):
        loader = DataLoader(ImageSet(df), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=2, pin_memory=True)
        patches, done = [], 0
        for x, _ in loader:
            f = backbone(x.to(dev, non_blocking=True))[:, idx_t]
            patches.append(f.cpu())
            done += x.size(0)
            if done % (BATCH_SIZE * 25) == 0:
                print(f"  {name} {done}/{len(df)}")
        emb = torch.cat(patches)                       # (N, D, H, W)
        torch.save(emb, CMP_DIR / f"patch_{name}.pt")
        torch.save(emb.mean(dim=(2, 3)), CMP_DIR / f"gap_{name}.pt")
        print(f"{name}: patch {tuple(emb.shape)}, gap {tuple(emb.shape[:2])}")
        del emb, patches

    val[["filepath", "label"]].assign(
        true_state=np.where(val.label == NORMAL_CLASS, "normal", "abnormal")
    ).to_csv(CMP_DIR / "val_index.csv", index=False)
    print(f"\nCached to {CMP_DIR}")


# ---------------------------------------------------------------- metrics

def calibrate(scores, is_abnormal):
    """Threshold maximising balanced accuracy; higher score = more abnormal."""
    order = np.sort(np.unique(scores))
    cands = (order[:-1] + order[1:]) / 2
    if len(cands) > 4000:                      # keep the sweep tractable
        cands = np.quantile(cands, np.linspace(0, 1, 4000))
    best_ba, best_t = -1.0, float(order[0])
    for t in cands:
        ba = 0.5 * ((scores[is_abnormal] > t).mean()
                    + (scores[~is_abnormal] <= t).mean())
        if ba > best_ba:
            best_ba, best_t = float(ba), float(t)
    return best_t, best_ba


def evaluate(name, scores, is_abnormal, extra=None):
    t, ba = calibrate(scores, is_abnormal)
    pred = scores > t
    tp = int((pred & is_abnormal).sum())
    fn = int((~pred & is_abnormal).sum())
    tn = int((~pred & ~is_abnormal).sum())
    fp = int((pred & ~is_abnormal).sum())
    row = {
        "method": name,
        "threshold": t,
        "balanced_accuracy": ba,
        "sensitivity_abnormal": tp / (tp + fn),
        "specificity_normal": tn / (tn + fp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    if extra:
        row.update(extra)
    print(f"  {name:<34} BA {ba:.4f}  sens {row['sensitivity_abnormal']:.4f}  "
          f"spec {row['specificity_normal']:.4f}")
    return row


# ---------------------------------------------------------------- one-class

def padim_scores(train_patch, val_patch, dev):
    n, d, h, w = train_patch.shape
    emb = train_patch.reshape(n, d, h * w)
    mean = emb.mean(dim=0)
    inv_cov = torch.empty(h * w, d, d)
    eye = torch.eye(d) * EPSILON
    for p in range(h * w):
        c = emb[:, :, p] - mean[:, p]
        inv_cov[p] = torch.linalg.inv((c.T @ c) / (n - 1) + eye)

    mean_d, inv_d = mean.to(dev), inv_cov.to(dev)
    out = []
    for i in range(0, len(val_patch), BATCH_SIZE):
        f = val_patch[i:i + BATCH_SIZE].to(dev)
        b = f.shape[0]
        f = f.reshape(b, d, h * w)
        c = (f - mean_d).permute(2, 0, 1)                  # (HW, B, D)
        tmp = torch.einsum("pij,pbj->pbi", inv_d, c)
        m2 = (c * tmp).sum(-1)                             # (HW, B)
        out.append(m2.clamp_min(0).sqrt().max(dim=0).values.cpu())
    return torch.cat(out).numpy()


def global_mahalanobis_scores(train_gap, val_gap):
    x = train_gap.numpy().astype(np.float64)
    mu = x.mean(axis=0)
    cov = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * EPSILON
    inv = np.linalg.inv(cov)
    v = val_gap.numpy().astype(np.float64) - mu
    return np.sqrt(np.maximum((v @ inv * v).sum(axis=1), 0))


def knn_scores(train_gap, val_gap, dev, k=KNN_K):
    a = val_gap.to(dev)
    b = train_gap.to(dev)
    out = []
    for i in range(0, len(a), 256):
        d = torch.cdist(a[i:i + 256], b)
        out.append(d.topk(k, largest=False).values.mean(dim=1).cpu())
    return torch.cat(out).numpy()


def patchcore_scores(train_patch, val_patch, dev, k=1):
    """Patch k-NN against a randomly subsampled coreset of Healthy patches."""
    n, d, h, w = train_patch.shape
    bank = train_patch.permute(0, 2, 3, 1).reshape(-1, d)
    rng = np.random.default_rng(SEED)
    sel = rng.choice(len(bank), min(CORESET_N, len(bank)), replace=False)
    coreset = bank[sel].to(dev)

    out = []
    for i in range(0, len(val_patch), BATCH_SIZE):
        f = val_patch[i:i + BATCH_SIZE].to(dev)
        b = f.shape[0]
        q = f.permute(0, 2, 3, 1).reshape(b, h * w, d)
        for j in range(b):
            dist = torch.cdist(q[j], coreset)
            out.append(dist.min(dim=1).values.max().item())
    return np.array(out)


def run_oneclass():
    dev = device()
    val_idx = pd.read_csv(CMP_DIR / "val_index.csv")
    is_ab = (val_idx.true_state == "abnormal").values

    train_gap = torch.load(CMP_DIR / "gap_healthy_train.pt", weights_only=False)
    val_gap = torch.load(CMP_DIR / "gap_val.pt", weights_only=False)
    train_patch = torch.load(CMP_DIR / "patch_healthy_train.pt", weights_only=False)
    val_patch = torch.load(CMP_DIR / "patch_val.pt", weights_only=False)

    print(f"Validation: {len(val_idx)} images "
          f"({(~is_ab).sum()} normal, {is_ab.sum()} abnormal)\n")

    rows, scores = [], {}

    s = padim_scores(train_patch, val_patch, dev)
    rows.append(evaluate("PaDiM (patch Gaussian)", s, is_ab)); scores["padim"] = s

    s = global_mahalanobis_scores(train_gap, val_gap)
    rows.append(evaluate("Global GAP + Mahalanobis", s, is_ab)); scores["global_maha"] = s

    s = knn_scores(train_gap, val_gap, dev)
    rows.append(evaluate(f"Global GAP + {KNN_K}-NN distance", s, is_ab)); scores["knn"] = s

    s = patchcore_scores(train_patch, val_patch, dev)
    rows.append(evaluate("Patch k-NN (random coreset)", s, is_ab)); scores["patchcore"] = s

    pd.DataFrame(rows).to_csv(CMP_DIR / "oneclass_results.csv", index=False)
    out = val_idx.copy()
    for k, v in scores.items():
        out[f"score_{k}"] = v
    out.to_csv(CMP_DIR / "oneclass_val_scores.csv", index=False)
    print(f"\nWrote oneclass_results.csv, oneclass_val_scores.csv to {CMP_DIR}")


# ---------------------------------------------------------------- supervised

def run_supervised(epochs=4):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = device()
    train, val = load_split("train"), load_split("val")

    # EfficientNet-B0, deliberately a different family from the ResNet50
    # used by the Domain-Specific DL Classifier, to limit shared inductive bias.
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model = model.to(dev)

    n_ab = int((train.label != NORMAL_CLASS).sum())
    n_no = int((train.label == NORMAL_CLASS).sum())
    weight = torch.tensor([len(train) / (2 * n_no), len(train) / (2 * n_ab)],
                          dtype=torch.float, device=dev)
    print(f"train: {n_no} normal / {n_ab} abnormal, weights "
          f"{weight.tolist()[0]:.3f} / {weight.tolist()[1]:.3f}")

    ds_train = ImageSet(train, with_label=True)
    tl = DataLoader(ds_train, batch_size=32,
                    shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    vl = DataLoader(ImageSet(val, with_label=True), batch_size=32,
                    shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=weight)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    for ep in range(1, epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
            seen += x.size(0)
        sched.step()
        print(f"  epoch {ep}/{epochs}  loss {tot/seen:.4f}")

    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in vl:
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                p = torch.softmax(model(x.to(dev)).float(), dim=1)[:, 1]
            probs += p.cpu().tolist()
            labels += y.tolist()

    scores = np.array(probs)
    is_ab = np.array(labels, dtype=bool)
    row = evaluate("Supervised binary (EfficientNet-B0)", scores, is_ab,
                   {"epochs": epochs, "backbone": "efficientnet_b0"})
    pd.DataFrame([row]).to_csv(CMP_DIR / "supervised_results.csv", index=False)
    torch.save(model.state_dict(), CMP_DIR / "premise_binary.pt")

    v = pd.read_csv(CMP_DIR / "val_index.csv")
    v["score_supervised"] = scores
    v.to_csv(CMP_DIR / "supervised_val_scores.csv", index=False)
    print(f"\nWrote supervised_results.csv, premise_binary.pt to {CMP_DIR}")


# ---------------------------------------------------------------- table

def table():
    parts = []
    for f in ("oneclass_results.csv", "supervised_results.csv"):
        p = CMP_DIR / f
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        raise SystemExit("No results yet. Run --stage oneclass first.")
    df = pd.concat(parts, ignore_index=True)
    cols = ["method", "balanced_accuracy", "sensitivity_abnormal",
            "specificity_normal", "threshold"]
    df = df[cols + ["tn", "fp", "fn", "tp"]].sort_values(
        "balanced_accuracy", ascending=False).reset_index(drop=True)
    df.to_csv(CMP_DIR / "premise_method_comparison.csv", index=False)

    print("\n" + "=" * 78)
    print("PREMISE VERIFIER METHOD COMPARISON (validation, n = 2731)")
    print("=" * 78)
    show = df[cols].copy()
    for c in cols[1:]:
        show[c] = show[c].round(4)
    print(show.to_string(index=False))
    print(f"\nBest: {df.iloc[0]['method']} "
          f"(balanced accuracy {df.iloc[0]['balanced_accuracy']:.4f})")
    print(f"\nWrote premise_method_comparison.csv to {CMP_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["features", "oneclass", "supervised", "table"])
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "features":
        cache_features()
    elif a.stage == "oneclass":
        run_oneclass()
    elif a.stage == "supervised":
        run_supervised(a.epochs)
    else:
        table()
