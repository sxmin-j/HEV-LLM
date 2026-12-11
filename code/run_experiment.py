"""
Main experiment - HEV-LLM (Heterogeneous External Verification) on the held-out test set.

    python run_experiment.py --config C1
    python run_experiment.py --config C5 --limit 100     # smoke test first
    python run_experiment.py --config C5                 # full run
    python run_experiment.py --summarise                 # table over finished runs

This is the one script that legitimately opens the test split; every other
component was fitted and calibrated without it.

Processing is organised in rounds rather than per image. Round 0 sends every
test image to the LLM; the verifiers then run as batches over all returned
outputs; only the images that failed carry into round 1, and so on. Each
retry is an independent request - no conversation history - so a retry
differs from the initial call only by the feedback block appended to the
prompt.

Configurations (Section 2.4.2):
    C1  standalone LLM, no verification, no retry
    C2  + DL label comparison
    C3  + premise verifier            (defined but not run in the paper)
    C4  + consistency verifier        (defined but not run in the paper)
    C5  complete architecture         (reported as C3 in the manuscript)

State is checkpointed after every round, so an interrupted run resumes
where it stopped instead of re-paying for completed calls.
"""

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")
RUN_DIR = OUT_DIR / "experiment"
SCRIPT_DIR = Path("/content")
sys.path.insert(0, str(SCRIPT_DIR))

MODEL = "gpt-4.1-2025-04-14"
MAX_RETRIES = 2
MAX_WORKERS = 4
API_RETRIES = 5
NORMAL_CLASS = "Healthy"

CLASSES = [
    "Bacterial Spot", "Early Blight", "Healthy", "Late Blight", "Leaf Mold",
    "Septoria Leaf Spot", "Spider Mites", "Target Spot",
    "Tomato Mosaic Virus", "Tomato Yellow Leaf Curl Virus",
]

CONFIGS = {
    "C1": {"dl_compare": False, "premise": False, "nli": False, "retry": False},
    "C2": {"dl_compare": True,  "premise": False, "nli": False, "retry": True},
    "C3": {"dl_compare": True,  "premise": True,  "nli": False, "retry": True},
    "C4": {"dl_compare": True,  "premise": False, "nli": True,  "retry": True},
    "C5": {"dl_compare": True,  "premise": True,  "nli": True,  "retry": True},
}

SYSTEM_PROMPT = (
    "You are analyzing a photograph of a single tomato leaf. "
    "Assign exactly one label from the provided list. "
    "In 'evidence', list the specific visual features you actually observe in "
    "the image (lesion shape, colour, margin, distribution, leaf condition). "
    "Describe only what is visible; do not name the disease inside an evidence "
    "item and do not justify your choice there. "
    "In 'explanation', state briefly how those observations lead to your label. "
    "Set 'premise_flag' to 'normal' if the leaf appears healthy overall and "
    "'abnormal' if it shows any disease or pest damage."
)

USER_PROMPT = (
    "Identify the condition of this tomato leaf. "
    "Choose one label from: " + ", ".join(CLASSES) + "."
)

SCHEMA = {
    "name": "leaf_diagnosis",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "conclusion": {"type": "string", "enum": CLASSES},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "explanation": {"type": "string"},
            "premise_flag": {"type": "string", "enum": ["normal", "abnormal"]},
        },
        "required": ["conclusion", "evidence", "explanation", "premise_flag"],
        "additionalProperties": False,
    },
}


# ------------------------------------------------------------------ feedback

def build_feedback(rec, cfg):
    """Assemble the retry block from whichever checks the configuration ran.

    The DL label is supplied as further evidence to weigh, not as the answer:
    the model must justify agreeing with it or explain rejecting it.
    """
    parts = []

    if cfg["premise"] and not rec.get("premise_match", True):
        signal = rec["premise_signal"]
        parts.append(
            f"An independent one-class model, which examined the image without "
            f"seeing your answer, judged this leaf to be {signal}. Your previous "
            f"answer implies the leaf is {rec['llm_implied_premise']}. "
            f"Re-examine whether the leaf is diseased at all."
        )

    if cfg["nli"] and not rec.get("nli_pass", True):
        ftype = rec.get("nli_failure")
        if ftype == "contradiction":
            parts.append(
                "A natural language inference model found your stated "
                "observations to conflict with your conclusion. Re-examine "
                "whether the features you listed actually indicate that label."
            )
        else:
            parts.append(
                "A natural language inference model found your stated "
                "observations insufficient to support your conclusion. "
                "Either describe the features that distinguish this condition, "
                "or reconsider the label."
            )

    if cfg["dl_compare"] and not rec.get("dl_match", True):
        parts.append(
            f"An independently trained image classifier, which did not see "
            f"your answer, predicted '{rec['dl_pred']}' while you answered "
            f"'{rec['llm_pred']}'. This is not necessarily correct. Re-examine "
            f"the image. If you now agree with '{rec['dl_pred']}', your evidence "
            f"must state the visual features that support it. If you still "
            f"disagree, your explanation must say why that label does not fit "
            f"what you observe."
        )

    if not parts:
        return ""
    return ("\n\nExternal verification of your previous answer raised the "
            "following:\n- " + "\n- ".join(parts) +
            "\n\nProduce a fresh analysis of the image in the same format.")


# ------------------------------------------------------------------ LLM

def get_client():
    from openai import OpenAI
    import os
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("OPENAI_API_KEY")
        except Exception:
            pass
    if not key:
        raise SystemExit("OPENAI_API_KEY not set.")
    return OpenAI(api_key=key)


def call_llm(client, image_path, feedback, image_id):
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": USER_PROMPT + feedback},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}",
                           "detail": "high"}},
        ]},
    ]
    for attempt in range(API_RETRIES):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=messages,
                response_format={"type": "json_schema", "json_schema": SCHEMA},
                temperature=0, max_tokens=600,
            )
            p = json.loads(r.choices[0].message.content)
            return {
                "image_id": image_id,
                "llm_pred": p["conclusion"],
                "llm_premise_flag": p["premise_flag"],
                "llm_evidence": " | ".join(p["evidence"]),
                "llm_explanation": p["explanation"],
                "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens,
                "api_error": "",
            }
        except Exception as e:
            if attempt == API_RETRIES - 1:
                return {"image_id": image_id, "llm_pred": None,
                        "llm_premise_flag": None, "llm_evidence": "",
                        "llm_explanation": "", "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "api_error": f"{type(e).__name__}: {e}"}
            time.sleep(2 ** attempt)


def llm_round(client, jobs):
    """jobs: list of (image_id, filepath, feedback). Returns list of records."""
    out, done = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(call_llm, client, fp, fb, iid)
                for iid, fp, fb in jobs]
        for f in as_completed(futs):
            out.append(f.result())
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)}", flush=True)
    return out


# ------------------------------------------------------------------ run

def load_test(limit=None):
    df = pd.read_csv(OUT_DIR / "split.csv")
    df = df[df.split == "test"].reset_index(drop=True)
    df.insert(0, "image_id", [f"test_{i:05d}" for i in range(len(df))])
    if limit:
        # Stratified subsample, so a smoke test keeps the class structure.
        total = len(df)
        df = pd.concat([
            g.sample(max(1, round(limit * len(g) / total)), random_state=42)
            for _, g in df.groupby("label")
        ]).sort_values("image_id").reset_index(drop=True)
        print(f"Limited to {len(df)} images (stratified).")
    return df


def precompute(test, cfg):
    """DL prediction and premise signal depend only on the image, so they are
    computed once and reused across retries."""
    import torch
    from torchvision.models import resnet50
    import torch.nn as nn
    from PIL import Image
    from torchvision import transforms
    from torch.utils.data import DataLoader, Dataset

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cols = {}

    if cfg["dl_compare"]:
        print("  DL classifier ...", flush=True)
        tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        class DS(Dataset):
            def __init__(self, paths): self.p = list(paths)
            def __len__(self): return len(self.p)
            def __getitem__(self, i):
                return tf(Image.open(self.p[i]).convert("RGB")), i

        model = resnet50()
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        model.load_state_dict(torch.load(OUT_DIR / "classifier.pt",
                                         map_location=dev))
        model.eval().to(dev)

        preds, confs = [], []
        with torch.no_grad():
            for x, _ in DataLoader(DS(test.filepath), batch_size=32,
                                   num_workers=2, pin_memory=True):
                p = torch.softmax(model(x.to(dev)).float(), dim=1)
                c, i = p.max(dim=1)
                preds += i.cpu().tolist()
                confs += c.cpu().tolist()
        cols["dl_pred"] = [CLASSES[i] for i in preds]
        cols["dl_confidence"] = np.round(confs, 4)
        del model
        torch.cuda.empty_cache()

    if cfg["premise"]:
        print("  premise verifier ...", flush=True)
        from premise_verifier import PremiseVerifier
        pv = PremiseVerifier.load()
        scores = pv.score(test.filepath.tolist())
        cols["anomaly_score"] = np.round(scores, 6)
        cols["premise_signal"] = np.where(scores > pv.threshold,
                                          "abnormal", "normal")
        del pv
        torch.cuda.empty_cache()

    return cols


def verify_round(records, test_idx, cfg, nli):
    """Apply whichever checks the configuration enables to one round's output."""
    for r in records:
        row = test_idx[r["image_id"]]
        r["true_label"] = row["label"]

        if cfg["premise"]:
            r["premise_signal"] = row["premise_signal"]
            r["anomaly_score"] = row["anomaly_score"]
            r["llm_implied_premise"] = (
                "normal" if r["llm_pred"] == NORMAL_CLASS else "abnormal")
            r["premise_match"] = r["premise_signal"] == r["llm_implied_premise"]
        if cfg["dl_compare"]:
            r["dl_pred"] = row["dl_pred"]
            r["dl_confidence"] = row["dl_confidence"]
            r["dl_match"] = r["dl_pred"] == r["llm_pred"]

    if cfg["nli"] and records:
        res = nli.verify([r["llm_evidence"] for r in records],
                         [r["llm_pred"] for r in records])
        for r, v in zip(records, res):
            r["nli_pass"] = v["consistency_pass"]
            r["nli_failure"] = v["failure_type"]
            r["p_entailment"] = round(v["p_entailment"], 6)

    for r in records:
        checks = []
        if cfg["premise"]:
            checks.append(r["premise_match"])
        if cfg["nli"]:
            checks.append(r["nli_pass"])
        if cfg["dl_compare"]:
            checks.append(r["dl_match"])
        r["all_passed"] = all(checks) if checks else True
    return records


def run(config_name, limit=None, resume=True):
    cfg = CONFIGS[config_name]
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{config_name}{'_limit' + str(limit) if limit else ''}"
    state_path = RUN_DIR / f"state_{tag}.json"

    test = load_test(limit)
    print(f"\n{config_name}: {len(test)} test images")
    print(f"  components: " + ", ".join(k for k, v in cfg.items() if v))

    print("\nPrecomputing image-level signals:", flush=True)
    cols = precompute(test, cfg)
    for k, v in cols.items():
        test[k] = v
    test_idx = {r.image_id: r._asdict() for r in test.itertuples()}

    state = {"rounds": [], "config": config_name, "n_images": len(test)}
    if resume and state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"\nResuming: {len(state['rounds'])} round(s) already done.")

    nli = None
    if cfg["nli"]:
        from nli_verifier import NLIVerifier
        nli = NLIVerifier.load()

    client = get_client()
    pending = list(test.image_id)
    history = {}

    for rnd in range(MAX_RETRIES + 1):
        if rnd < len(state["rounds"]):
            saved = state["rounds"][rnd]
            for r in saved["records"]:
                history.setdefault(r["image_id"], []).append(r)
            pending = saved["pending_next"]
            print(f"\nRound {rnd}: loaded from checkpoint "
                  f"({len(saved['records'])} records)")
            continue
        if not pending:
            break

        print(f"\nRound {rnd}: {len(pending)} image(s)", flush=True)
        jobs = []
        for iid in pending:
            fb = ""
            if rnd > 0:
                fb = build_feedback(history[iid][-1], cfg)
            jobs.append((iid, test_idx[iid]["filepath"], fb))

        records = llm_round(client, jobs)
        dead = [r for r in records if r["llm_pred"] is None]
        records = [r for r in records if r["llm_pred"] is not None]
        if dead:
            print(f"    {len(dead)} call(s) failed after retries")
            for d in dead[:5]:
                print(f"      {d['image_id']}: {d['api_error']}")
            (RUN_DIR / f"api_failures_{tag}.json").write_text(
                json.dumps(dead, indent=2))

        records = verify_round(records, test_idx, cfg, nli)
        for r in records:
            r["round"] = rnd
            history.setdefault(r["image_id"], []).append(r)

        if cfg["retry"]:
            pending = [r["image_id"] for r in records if not r["all_passed"]]
        else:
            pending = []

        state["rounds"].append({
            "round": rnd,
            "records": [{k: (bool(v) if isinstance(v, np.bool_) else
                             float(v) if isinstance(v, np.floating) else v)
                         for k, v in r.items()} for r in records],
            "pending_next": pending,
        })
        state_path.write_text(json.dumps(state))
        n_pass = len(records) - len(pending)
        print(f"    passed {n_pass}, carrying {len(pending)} forward")

    finalise(config_name, tag, test, history, cfg)


def finalise(config_name, tag, test, history, cfg):
    rows = []
    for r in test.itertuples():
        h = history.get(r.image_id, [])
        if not h:
            rows.append({"image_id": r.image_id, "true_label": r.label,
                         "status": "api_failure", "final_label": None,
                         "n_rounds": 0})
            continue
        last = h[-1]
        resolved = last.get("all_passed", True)
        adopted = None
        if cfg["dl_compare"] and len(h) > 1:
            prev = h[-2]
            if not prev.get("dl_match", True):
                adopted = last["llm_pred"] == prev["dl_pred"]

        rows.append({
            "image_id": r.image_id,
            "filepath": r.filepath,
            "true_label": r.label,
            "status": "resolved" if resolved else "unresolved",
            "final_label": last["llm_pred"] if resolved else None,
            "last_llm_label": last["llm_pred"],
            "initial_llm_label": h[0]["llm_pred"],
            "dl_pred": last.get("dl_pred"),
            "premise_signal": last.get("premise_signal"),
            "premise_match_final": last.get("premise_match"),
            "nli_pass_final": last.get("nli_pass"),
            "nli_failure_final": last.get("nli_failure"),
            "n_rounds": len(h),
            "n_retries": len(h) - 1,
            "adopted_dl_label": adopted,
            "prompt_tokens": sum(x["prompt_tokens"] for x in h),
            "completion_tokens": sum(x["completion_tokens"] for x in h),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RUN_DIR / f"results_{tag}.csv", index=False)
    json.dump({k: [dict(x) for x in v] for k, v in history.items()},
              open(RUN_DIR / f"trace_{tag}.json", "w"))

    summarise_one(df, config_name, tag)


def summarise_one(df, config_name, tag):
    n = len(df)
    resolved = df.status == "resolved"
    correct_strict = (df.final_label == df.true_label) & resolved
    acc_strict = float(correct_strict.mean())
    acc_resolved = float((df.loc[resolved, "final_label"]
                          == df.loc[resolved, "true_label"]).mean()) \
        if resolved.any() else float("nan")

    init_correct = df.initial_llm_label == df.true_label
    corrected = int((~init_correct & correct_strict).sum())
    corrupted = int((init_correct & ~correct_strict).sum())

    m = {
        "configuration": config_name,
        "n": n,
        "accuracy_strict": acc_strict,
        "macro_f1_strict": macro_f1(df.true_label,
                                    df.final_label.where(resolved)),
        "accuracy_resolved_only": acc_resolved,
        "resolved_rate": float(resolved.mean()),
        "unresolved_rate": float((df.status == "unresolved").mean()),
        "initial_llm_accuracy": float(init_correct.mean()),
        "correction_rate": corrected / max(1, int((~init_correct).sum())),
        "corruption_rate": corrupted / max(1, int(init_correct.sum())),
        "retry_trigger_rate": float((df.n_retries > 0).mean()),
        "mean_retries": float(df.n_retries.mean()),
        "dl_adoption_rate": float(df.adopted_dl_label.dropna().mean())
            if df.adopted_dl_label.notna().any() else None,
        "prompt_tokens": int(df.prompt_tokens.sum()),
        "completion_tokens": int(df.completion_tokens.sum()),
    }
    json.dump(m, open(RUN_DIR / f"metrics_{tag}.json", "w"), indent=2)

    print("\n" + "=" * 60)
    print(f"{config_name}  (n = {n})")
    print("=" * 60)
    print(f"  Accuracy (strict)            {m['accuracy_strict']:.4f}")
    print(f"  Macro F1 (strict)            {m['macro_f1_strict']:.4f}")
    print(f"  Accuracy (resolved only)     {m['accuracy_resolved_only']:.4f}")
    print(f"  Unresolved rate              {m['unresolved_rate']:.4f}")
    print(f"  Initial LLM accuracy         {m['initial_llm_accuracy']:.4f}")
    print(f"  Correction rate              {m['correction_rate']:.4f}")
    print(f"  Corruption rate              {m['corruption_rate']:.4f}")
    print(f"  Retry trigger rate           {m['retry_trigger_rate']:.4f}")
    print(f"  Mean retries                 {m['mean_retries']:.4f}")
    if m["dl_adoption_rate"] is not None:
        print(f"  DL-label adoption rate       {m['dl_adoption_rate']:.4f}")
    print(f"  Tokens  {m['prompt_tokens']:,} prompt + "
          f"{m['completion_tokens']:,} completion")
    print(f"\nWrote results_{tag}.csv, metrics_{tag}.json, trace_{tag}.json")


def macro_f1(y_true, y_pred):
    f1s = []
    for c in CLASSES:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def summarise_all():
    rows = []
    for f in sorted(RUN_DIR.glob("metrics_*.json")):
        rows.append(json.loads(f.read_text()))
    if not rows:
        raise SystemExit("No finished runs in " + str(RUN_DIR))
    df = pd.DataFrame(rows)
    cols = ["configuration", "n", "accuracy_strict", "macro_f1_strict",
            "unresolved_rate", "correction_rate", "corruption_rate",
            "retry_trigger_rate", "dl_adoption_rate"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(RUN_DIR / "configuration_comparison.csv", index=False)
    show = df.copy()
    for c in show.columns[2:]:
        show[c] = pd.to_numeric(show[c], errors="coerce").round(4)
    print("\n" + "=" * 96)
    print("CONFIGURATION COMPARISON")
    print("=" * 96)
    print(show.to_string(index=False))
    print(f"\nWrote configuration_comparison.csv to {RUN_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        summarise_all()
    elif a.config:
        run(a.config, a.limit, resume=not a.no_resume)
    else:
        ap.print_help()
