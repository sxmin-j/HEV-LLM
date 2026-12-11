"""
Evidence-Conclusion Consistency Verifier - pretrained NLI, no fine-tuning.

    python nli_verifier.py --stage build      # synthesise negatives, split
    python nli_verifier.py --stage compare    # rank candidates on development
    python nli_verifier.py --stage calibrate  # threshold on calibration half
    python nli_verifier.py --stage report     # reprint

Input: the manually labelled pair file (default
/content/drive/MyDrive/nli_label.csv) with its `consistent` column filled.
Every LLM-generated pair there was judged consistent, so the set contains no
negatives and cannot by itself fix a decision threshold.

Negatives are therefore synthesised from the same premises by a fixed rule
needing no human judgement: an observation that led the LLM to a disease
conclusion is paired with "Healthy", and one that led it to "Healthy" is
paired with a visually distinctive disease. Either pairing is clearly
unsupported by the stated observation.

The 200 pairs are split by image, so a premise never appears in both halves:
development selects the model, calibration fixes the threshold. That no real
LLM pair was judged inconsistent is reported as an observation, not used for
calibration.

Pipeline use:
    v = NLIVerifier.load()
    v.verify(evidence_list, conclusion_labels)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")
NLI_DIR = OUT_DIR / "nli_verifier"
DEFAULT_LABELS = Path("/content/drive/MyDrive/nli_label.csv")

CANDIDATES = [
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "cross-encoder/nli-deberta-v3-base",
    "roberta-large-mnli",
]
NORMAL_CLASS = "Healthy"
# Paired with a "Healthy" observation: large dark water-soaked necrosis is the
# most visually distinctive disease in the label set, so its absence from a
# clean-leaf description is unambiguous.
CONTRASTIVE_DISEASE = "Late Blight"
MAX_LEN = 256
BATCH = 16
SEED = 42


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def premise_text(raw):
    """Evidence items are stored joined by ' | '; make them one passage."""
    parts = [p.strip().rstrip(".") for p in str(raw).split("|") if p.strip()]
    return ". ".join(parts) + "." if parts else str(raw)


def hypothesis_for(label):
    return f"This leaf shows {label}."


# ---------------------------------------------------------------- build

def build(labels_path):
    NLI_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(labels_path)
    for col in ("image_id", "llm_pred", "premise", "consistent"):
        if col not in df.columns:
            raise SystemExit(f"Column '{col}' missing from {labels_path}")
    if df.consistent.isna().any():
        raise SystemExit("Some rows have an empty 'consistent' value.")

    df["consistent"] = df.consistent.astype(int)
    print(f"Labelled LLM pairs: {len(df)} "
          f"({int((df.consistent == 1).sum())} consistent, "
          f"{int((df.consistent == 0).sum())} inconsistent)")

    pos = pd.DataFrame({
        "image_id": df.image_id,
        "premise": df.premise.map(premise_text),
        "conclusion": df.llm_pred,
        "hypothesis": df.llm_pred.map(hypothesis_for),
        "consistent": df.consistent,
        "origin": "llm_output",
    })

    neg_label = np.where(df.llm_pred == NORMAL_CLASS,
                         CONTRASTIVE_DISEASE, NORMAL_CLASS)
    neg = pd.DataFrame({
        "image_id": df.image_id,
        "premise": df.premise.map(premise_text),
        "conclusion": neg_label,
        "hypothesis": [hypothesis_for(c) for c in neg_label],
        "consistent": 0,
        "origin": "synthetic_negative",
    })
    print(f"Synthesised {len(neg)} negatives "
          f"({int((neg.conclusion == NORMAL_CLASS).sum())} paired with "
          f"'{NORMAL_CLASS}', "
          f"{int((neg.conclusion == CONTRASTIVE_DISEASE).sum())} with "
          f"'{CONTRASTIVE_DISEASE}').")

    ids = np.sort(df.image_id.unique())
    shuffled = np.random.default_rng(SEED).permutation(ids)
    dev_ids = set(shuffled[: len(shuffled) // 2])

    pairs = pd.concat([pos, neg], ignore_index=True)
    pairs["split"] = np.where(pairs.image_id.isin(dev_ids),
                              "development", "calibration")
    pairs.to_csv(NLI_DIR / "nli_pairs.csv", index=False)

    tab = pairs.pivot_table(index="split", columns="consistent",
                            aggfunc="size", fill_value=0)
    tab.columns = ["inconsistent", "consistent"][: tab.shape[1]]
    print(f"\n{tab.to_string()}")
    print(f"\nImages: {len(dev_ids)} development, "
          f"{len(ids) - len(dev_ids)} calibration (seed {SEED})")
    print(f"Wrote nli_pairs.csv to {NLI_DIR}")


# ---------------------------------------------------------------- scoring

def entailment_index(cfg):
    """Label order differs between checkpoints - read it from the config."""
    for i, name in cfg.id2label.items():
        if str(name).lower().startswith("entail"):
            return int(i)
    raise SystemExit(f"No entailment label in {cfg.id2label}")


@torch.no_grad()
def score_pairs(model_name, premises, hypotheses, dev):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval().to(dev)
    ent_i = entailment_index(model.config)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}

    chunks = []
    for i in range(0, len(premises), BATCH):
        enc = tok(premises[i:i + BATCH], hypotheses[i:i + BATCH],
                  truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(dev)
        chunks.append(torch.softmax(model(**enc).logits.float(), dim=1).cpu())
    probs = torch.cat(chunks).numpy()

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return probs, ent_i, id2label


def sweep(scores, is_consistent):
    """Threshold maximising balanced accuracy; higher entailment = consistent."""
    pos, neg = scores[is_consistent], scores[~is_consistent]
    if len(pos) == 0 or len(neg) == 0:
        raise SystemExit("Both classes must be present to calibrate.")
    order = np.sort(np.unique(scores))
    cands = (order[:-1] + order[1:]) / 2 if len(order) > 1 else order
    best_ba, best_t = -1.0, float(cands[0])
    for t in cands:
        ba = 0.5 * ((pos >= t).mean() + (neg < t).mean())
        if ba > best_ba:
            best_ba, best_t = float(ba), float(t)
    return best_t, best_ba


def macro_f1(y_true, y_pred):
    f1s = []
    for c in (0, 1):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def metrics_at(scores, y, t):
    pred = scores >= t
    tp = int((pred & y).sum()); fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum()); fp = int((pred & ~y).sum())
    return {
        "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": macro_f1(y.astype(int), pred.astype(int)),
        "recall_consistent": tp / (tp + fn),
        "recall_inconsistent": tn / (tn + fp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


# ---------------------------------------------------------------- compare

def compare():
    dev = device()
    pairs = pd.read_csv(NLI_DIR / "nli_pairs.csv")
    d = pairs[pairs.split == "development"].reset_index(drop=True)
    y = d.consistent.values.astype(bool)
    print(f"Development set: {len(d)} pairs "
          f"({int(y.sum())} consistent, {int((~y).sum())} inconsistent)\n")

    rows = []
    for name in CANDIDATES:
        print(f"Scoring {name} ...")
        try:
            probs, ent_i, id2label = score_pairs(
                name, d.premise.tolist(), d.hypothesis.tolist(), dev)
        except Exception as e:
            print(f"  skipped ({type(e).__name__}: {e})")
            continue
        s = probs[:, ent_i]
        t, _ = sweep(s, y)
        m = metrics_at(s, y, t)
        rows.append({"model": name, "threshold_dev": t,
                     "entailment_index": ent_i,
                     "label_order": json.dumps(id2label), **m})
        print(f"  BA {m['balanced_accuracy']:.4f}  acc {m['accuracy']:.4f}  "
              f"macroF1 {m['macro_f1']:.4f}")

    if not rows:
        raise SystemExit("No candidate could be scored.")

    res = pd.DataFrame(rows).sort_values(
        "balanced_accuracy", ascending=False).reset_index(drop=True)
    res.to_csv(NLI_DIR / "nli_model_comparison.csv", index=False)

    print("\n" + "=" * 74)
    print("CANDIDATE COMPARISON (development set)")
    print("=" * 74)
    cols = ["model", "balanced_accuracy", "accuracy", "macro_f1",
            "recall_consistent", "recall_inconsistent"]
    show = res[cols].copy()
    for c in cols[1:]:
        show[c] = show[c].round(4)
    print(show.to_string(index=False))
    print(f"\nSelected: {res.iloc[0]['model']}")
    print("Run --stage calibrate to fix its threshold on the held-back half.")


# ---------------------------------------------------------------- calibrate

def calibrate():
    dev = device()
    res = pd.read_csv(NLI_DIR / "nli_model_comparison.csv")
    name = res.iloc[0]["model"]
    pairs = pd.read_csv(NLI_DIR / "nli_pairs.csv")

    c = pairs[pairs.split == "calibration"].reset_index(drop=True)
    y = c.consistent.values.astype(bool)
    print(f"Calibrating {name} on {len(c)} calibration pairs "
          f"({int(y.sum())} consistent, {int((~y).sum())} inconsistent).")

    probs, ent_i, id2label = score_pairs(
        name, c.premise.tolist(), c.hypothesis.tolist(), dev)
    s = probs[:, ent_i]
    t, _ = sweep(s, y)
    m = metrics_at(s, y, t)

    c = c.copy()
    c["p_entailment"] = s
    for i, lab in id2label.items():
        if i != ent_i:
            c[f"p_{lab.lower()}"] = probs[:, i]
    c["predicted_consistent"] = (s >= t).astype(int)
    c.to_csv(NLI_DIR / "nli_calibration_scores.csv", index=False)

    # Pass rate on the real LLM outputs, reported separately from calibration.
    real = pairs[pairs.origin == "llm_output"].reset_index(drop=True)
    rp, rent, _ = score_pairs(name, real.premise.tolist(),
                              real.hypothesis.tolist(), dev)
    rs = rp[:, rent]
    real = real.copy()
    real["p_entailment"] = rs
    real["consistency_pass"] = (rs >= t).astype(int)
    real.to_csv(NLI_DIR / "nli_real_output_scores.csv", index=False)

    json.dump({
        "selected_model": name,
        "entailment_index": int(ent_i),
        "label_order": id2label,
        "threshold": float(t),
        "threshold_criterion": "maximum balanced accuracy on the calibration split",
        "max_length": MAX_LEN,
        "fine_tuned": False,
        "negative_pairs": "synthetic, fixed rule (see build stage)",
        "split_seed": SEED,
        "calibration_metrics": m,
        "real_llm_pair_pass_rate": float((rs >= t).mean()),
        "n_real_llm_pairs": int(len(real)),
        "n_real_llm_inconsistent_by_manual_label": int((real.consistent == 0).sum()),
    }, open(NLI_DIR / "nli_config.json", "w"), indent=2)

    report()


def report():
    cfg = json.loads((NLI_DIR / "nli_config.json").read_text())
    m = cfg["calibration_metrics"]
    print("\n" + "=" * 66)
    print("EVIDENCE-CONCLUSION CONSISTENCY VERIFIER")
    print("=" * 66)
    print(f"  Model                            {cfg['selected_model']}")
    print(f"  Threshold                        {cfg['threshold']:.6f}")
    print(f"  Balanced accuracy (calibration)  {m['balanced_accuracy']:.4f}")
    print(f"  Accuracy                         {m['accuracy']:.4f}")
    print(f"  Macro F1                         {m['macro_f1']:.4f}")
    print(f"  Recall, consistent               {m['recall_consistent']:.4f}")
    print(f"  Recall, inconsistent             {m['recall_inconsistent']:.4f}")
    print(f"\n  Real LLM pairs passing           "
          f"{cfg['real_llm_pair_pass_rate']:.4f} "
          f"({cfg['n_real_llm_pairs']} pairs)")
    print(f"  Manually judged inconsistent     "
          f"{cfg['n_real_llm_inconsistent_by_manual_label']}")
    print("\nThreshold and criterion go in Methods; the rates above, and the "
          "pass rate on real LLM output, go in Results.")


class NLIVerifier:
    """Inference-time interface for the pipeline."""

    def __init__(self, model_name, threshold, ent_index, dev=None):
        self.dev = dev or device()
        self.threshold = threshold
        self.ent = ent_index
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval().to(self.dev)
        self.id2label = {int(k): str(v)
                         for k, v in self.model.config.id2label.items()}

    @classmethod
    def load(cls, dev=None):
        cfg = json.loads((NLI_DIR / "nli_config.json").read_text())
        return cls(cfg["selected_model"], cfg["threshold"],
                   cfg["entailment_index"], dev)

    @torch.no_grad()
    def verify(self, evidence_list, conclusions):
        """One record per pair: the pass/fail call and, on failure, whether the
        evidence is merely insufficient (neutral) or actively conflicting
        (contradiction). The two produce different retry feedback.
        """
        prem = [premise_text(e) for e in evidence_list]
        hyp = [hypothesis_for(c) for c in conclusions]
        chunks = []
        for i in range(0, len(prem), BATCH):
            enc = self.tok(prem[i:i + BATCH], hyp[i:i + BATCH],
                           truncation=True, max_length=MAX_LEN,
                           padding=True, return_tensors="pt").to(self.dev)
            chunks.append(torch.softmax(
                self.model(**enc).logits.float(), dim=1).cpu())
        probs = torch.cat(chunks).numpy()

        out = []
        for row in probs:
            p_ent = float(row[self.ent])
            passed = p_ent >= self.threshold
            others = {self.id2label[i].lower(): float(row[i])
                      for i in range(len(row)) if i != self.ent}
            failure = None
            if not passed:
                contra = next((k for k in others if k.startswith("contra")), None)
                neutral = next((k for k in others if k.startswith("neut")), None)
                if contra and neutral:
                    failure = ("contradiction"
                               if others[contra] >= others[neutral] else "neutral")
                else:
                    failure = "insufficient"
            out.append({
                "p_entailment": p_ent,
                "probabilities": {**others, "entailment": p_ent},
                "consistency_pass": passed,
                "failure_type": failure,
            })
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["build", "compare", "calibrate", "report"])
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    a = ap.parse_args()
    if a.stage == "build":
        build(Path(a.labels))
    elif a.stage == "compare":
        compare()
    elif a.stage == "calibrate":
        calibrate()
    else:
        report()
