"""
One-Class DL Premise Verifier - global embedding + k-NN distance.

    python premise_verifier.py --stage fit        # build the Healthy memory bank
    python premise_verifier.py --stage calibrate  # exact threshold on validation
    python premise_verifier.py --stage report     # reprint metrics

Selected by comparing four one-class methods on the validation split
(see premise_compare.py); global GAP + k-NN gave the highest balanced
accuracy. Configuration:

  backbone      WideResNet50-2, ImageNet weights, frozen
  layers        layer2 + layer3, upsampled to layer2's grid, concatenated
  reduction     550 randomly selected channels, seed 42
  embedding     global average pool over the spatial grid -> one vector
  score         mean Euclidean distance to the k nearest Healthy embeddings
  threshold     maximises balanced accuracy on the labelled validation split

Fitted on Healthy TRAIN images only. Threshold calibrated on VALIDATION.
The held-out test split is never opened by this module.

Pipeline use:
    v = PremiseVerifier.load()
    signal = v.verify(image_paths, llm_predictions)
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
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")
PV_DIR = OUT_DIR / "premise_verifier"

SEED = 42
LAYERS = ("layer2", "layer3")
N_FEATURES = 550
K = 5
IMG_SIZE, RESIZE = 224, 256
BATCH_SIZE = 16
NORMAL_CLASS = "Healthy"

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
        raise SystemExit(
            "The held-out test split must not be read during verifier "
            "development or threshold calibration."
        )
    df = pd.read_csv(OUT_DIR / "split.csv")
    return df[df.split == which].reset_index(drop=True)


class PathSet(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert("RGB")), i


class Embedder(nn.Module):
    """Frozen WideResNet50-2 -> 550-d global embedding per image."""

    def __init__(self, channel_idx):
        super().__init__()
        self.net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("idx", torch.as_tensor(channel_idx, dtype=torch.long))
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
        feats = [ref] + [
            F.interpolate(self.taps[n], size=ref.shape[-2:], mode="nearest")
            for n in LAYERS[1:]
        ]
        f = torch.cat(feats, dim=1)[:, self.idx]
        return f.mean(dim=(2, 3))                 # global average pool

    @torch.no_grad()
    def embed_paths(self, paths, dev, desc=""):
        loader = DataLoader(PathSet(paths), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=2, pin_memory=True)
        out, done = [], 0
        for x, _ in loader:
            out.append(self(x.to(dev, non_blocking=True)).cpu())
            done += x.size(0)
            if desc and done % (BATCH_SIZE * 25) == 0:
                print(f"  {desc} {done}/{len(paths)}")
        return torch.cat(out)


def knn_distance(query, bank, dev, k=K):
    """Mean Euclidean distance to the k nearest bank vectors."""
    q, b = query.to(dev), bank.to(dev)
    out = []
    for i in range(0, len(q), 256):
        d = torch.cdist(q[i:i + 256], b)
        out.append(d.topk(k, largest=False).values.mean(dim=1).cpu())
    return torch.cat(out).numpy()


def exact_threshold(scores, is_abnormal):
    """Sweep every midpoint between adjacent observed scores - no subsampling."""
    order = np.sort(np.unique(scores))
    cands = (order[:-1] + order[1:]) / 2
    pos, neg = scores[is_abnormal], scores[~is_abnormal]
    best_ba, best_t = -1.0, float(order[0])
    for t in cands:
        ba = 0.5 * ((pos > t).mean() + (neg <= t).mean())
        if ba > best_ba:
            best_ba, best_t = float(ba), float(t)
    return best_t, best_ba


def fit():
    torch.manual_seed(SEED)
    PV_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()

    rng = np.random.default_rng(SEED)
    total_ch = 512 + 1024
    idx = np.sort(rng.choice(total_ch, N_FEATURES, replace=False))

    train = load_split("train")
    normal = train[train.label == NORMAL_CLASS].reset_index(drop=True)
    print(f"Building memory bank from {len(normal)} {NORMAL_CLASS} "
          f"training images (of {len(train)}).")
    print(f"Selected {N_FEATURES} of {total_ch} channels (seed {SEED}).")

    emb = Embedder(idx).to(dev).embed_paths(normal.filepath.tolist(), dev, "embed")
    print(f"Memory bank: {tuple(emb.shape)}")

    torch.save({"bank": emb, "channel_idx": idx}, PV_DIR / "premise_bank.pt")
    (PV_DIR / "premise_config.json").write_text(json.dumps({
        "method": "one-class global embedding + k-NN distance",
        "selected_over": ["PaDiM patch Gaussian", "global GAP + Mahalanobis",
                          "global GAP + k-NN", "patch k-NN (random coreset)"],
        "backbone": "wide_resnet50_2",
        "backbone_weights": "IMAGENET1K_V1",
        "backbone_frozen": True,
        "layers": list(LAYERS),
        "channels_before_reduction": total_ch,
        "n_features_after_reduction": N_FEATURES,
        "feature_selection_seed": SEED,
        "pooling": "global average over spatial grid",
        "distance": "Euclidean",
        "k": K,
        "image_score": f"mean distance to {K} nearest Healthy embeddings",
        "preprocessing": f"Resize {RESIZE}, CenterCrop {IMG_SIZE}, ImageNet normalisation",
        "normal_class": NORMAL_CLASS,
        "n_bank_images": int(len(normal)),
    }, indent=2))
    print(f"\nWrote premise_bank.pt, premise_config.json to {PV_DIR}")


def calibrate():
    dev = device()
    stats = torch.load(PV_DIR / "premise_bank.pt", weights_only=False)
    embedder = Embedder(stats["channel_idx"]).to(dev)

    val = load_split("val").copy()
    n_norm = int((val.label == NORMAL_CLASS).sum())
    print(f"Scoring {len(val)} validation images "
          f"({n_norm} {NORMAL_CLASS}, {len(val) - n_norm} abnormal).")

    q = embedder.embed_paths(val.filepath.tolist(), dev, "score")
    s = knn_distance(q, stats["bank"], dev)
    y = (val.label != NORMAL_CLASS).values

    t, ba = exact_threshold(s, y)
    pred = s > t

    val["anomaly_score"] = s
    val["true_state"] = np.where(y, "abnormal", "normal")
    val["predicted_state"] = np.where(pred, "abnormal", "normal")
    val[["filepath", "label", "true_state", "anomaly_score",
         "predicted_state"]].to_csv(PV_DIR / "val_scores.csv", index=False)

    tp = int((pred & y).sum()); fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum()); fp = int((pred & ~y).sum())
    cm = pd.DataFrame([[tn, fp], [fn, tp]],
                      index=["true normal (Healthy)", "true abnormal"],
                      columns=["pred normal", "pred abnormal"])
    cm.to_csv(PV_DIR / "val_confusion_matrix.csv")

    metrics = {
        "threshold": t,
        "threshold_criterion": "maximum balanced accuracy on validation",
        "balanced_accuracy": ba,
        "sensitivity_abnormal": tp / (tp + fn),
        "specificity_normal": tn / (tn + fp),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_validation": int(len(val)),
        "n_normal": tn + fp,
        "n_abnormal": tp + fn,
        "k": K,
    }
    (PV_DIR / "premise_metrics.json").write_text(json.dumps(metrics, indent=2))
    report(metrics, cm)
    print(f"\nWrote val_scores.csv, val_confusion_matrix.csv, "
          f"premise_metrics.json to {PV_DIR}")


def report(metrics=None, cm=None):
    if metrics is None:
        metrics = json.loads((PV_DIR / "premise_metrics.json").read_text())
        cm = pd.read_csv(PV_DIR / "val_confusion_matrix.csv", index_col=0)
    print("\n" + "=" * 60)
    print("ONE-CLASS DL PREMISE VERIFIER - VALIDATION")
    print("=" * 60)
    print(f"  Threshold                        {metrics['threshold']:.6f}")
    print(f"  Balanced accuracy                {metrics['balanced_accuracy']:.4f}")
    print(f"  Sensitivity (abnormal detected)  {metrics['sensitivity_abnormal']:.4f}")
    print(f"  Specificity (Healthy retained)   {metrics['specificity_normal']:.4f}")
    print(f"\n{cm.to_string()}")
    print("\nMethods gets the threshold and the criterion; the confusion "
          "matrix and the rates belong in Results.")


class PremiseVerifier:
    """Inference-time interface for the full pipeline."""

    def __init__(self, bank, channel_idx, threshold, dev=None):
        self.dev = dev or device()
        self.bank = bank.to(self.dev)
        self.threshold = threshold
        self.embedder = Embedder(channel_idx).to(self.dev)

    @classmethod
    def load(cls, dev=None):
        stats = torch.load(PV_DIR / "premise_bank.pt", weights_only=False)
        m = json.loads((PV_DIR / "premise_metrics.json").read_text())
        return cls(stats["bank"], stats["channel_idx"], m["threshold"], dev)

    def score(self, image_paths):
        q = self.embedder.embed_paths(list(image_paths), self.dev)
        return knn_distance(q, self.bank, self.dev)

    def verify(self, image_paths, llm_predictions):
        """Compare each LLM prediction's implied premise with the image signal.

        Returns one record per image: the anomaly score, the verifier's
        normal/abnormal call, the premise the LLM prediction implies, and
        whether the two agree. A disagreement is what triggers feedback.
        """
        scores = self.score(image_paths)
        out = []
        for path, pred, s in zip(image_paths, llm_predictions, scores):
            signal = "abnormal" if s > self.threshold else "normal"
            implied = "normal" if pred == NORMAL_CLASS else "abnormal"
            out.append({
                "filepath": str(path),
                "anomaly_score": float(s),
                "verifier_signal": signal,
                "llm_implied_premise": implied,
                "premise_match": signal == implied,
            })
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["fit", "calibrate", "report"])
    a = ap.parse_args()
    {"fit": fit, "calibrate": calibrate, "report": report}[a.stage]()
