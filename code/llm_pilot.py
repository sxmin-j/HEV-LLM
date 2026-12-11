"""
Multimodal LLM pilot on the same 100 images the DL classifier just saw.

    python llm_pilot.py --list-models          # see what your key can reach
    python llm_pilot.py --model <exact-id>     # run the pilot
    python llm_pilot.py --analyze              # recompute numbers, no API calls

Reads  outputs/pilot_dl.csv + outputs/pilot_images/
Writes outputs/pilot_llm.csv, outputs/pilot_joined.csv, outputs/nli_heldout_raw.csv

Use a pinned snapshot id (one with a date in it), not a floating alias.
A floating alias can silently point at a different model months from now,
which would make the paper irreproducible.
"""

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

OUT_DIR = Path("/content/outputs")
PILOT_DL = OUT_DIR / "pilot_dl.csv"
PILOT_IMAGES = OUT_DIR / "pilot_images"
MAX_WORKERS = 4
MAX_RETRIES = 5

CLASSES = [
    "Bacterial Spot", "Early Blight", "Healthy", "Late Blight", "Leaf Mold",
    "Septoria Leaf Spot", "Spider Mites", "Target Spot",
    "Tomato Mosaic Virus", "Tomato Yellow Leaf Curl Virus",
]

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
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Observed visual features, one per item.",
            },
            "explanation": {"type": "string"},
            "premise_flag": {"type": "string", "enum": ["normal", "abnormal"]},
        },
        "required": ["conclusion", "evidence", "explanation", "premise_flag"],
        "additionalProperties": False,
    },
}


def get_client():
    from openai import OpenAI
    try:
        from google.colab import userdata
        key = userdata.get("OPENAI_API_KEY")
    except Exception:
        import os
        key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("No API key. Add OPENAI_API_KEY in the Colab key panel.")
    return OpenAI(api_key=key)


def list_models():
    client = get_client()
    ids = sorted(m.id for m in client.models.list())
    print("Models reachable with this key:\n")
    for i in ids:
        print(" ", i)
    print("\nPick a vision-capable snapshot with a date in the id.")


def encode(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def query_one(client, model, image_path, image_id):
    """One image -> one structured diagnosis. Retries on transient errors."""
    b64 = encode(image_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": USER_PROMPT},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
        ]},
    ]

    for attempt in range(MAX_RETRIES):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_schema", "json_schema": SCHEMA},
                temperature=0,
                max_tokens=600,
            )
            parsed = json.loads(r.choices[0].message.content)
            return {
                "image_id": image_id,
                "llm_pred": parsed["conclusion"],
                "llm_premise_flag": parsed["premise_flag"],
                "llm_evidence": " | ".join(parsed["evidence"]),
                "llm_explanation": parsed["explanation"],
                "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens,
                "error": "",
            }
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                return {"image_id": image_id, "llm_pred": None,
                        "llm_premise_flag": None, "llm_evidence": "",
                        "llm_explanation": "", "prompt_tokens": 0,
                        "completion_tokens": 0, "error": f"{type(e).__name__}: {e}"}
            time.sleep(2 ** attempt)


def run(model):
    if not PILOT_DL.exists():
        raise SystemExit(f"{PILOT_DL} not found. Run --stage pilot first.")

    dl = pd.read_csv(PILOT_DL)
    paths = {p.stem: p for p in PILOT_IMAGES.iterdir() if p.is_file()}
    missing = set(dl.image_id) - set(paths)
    if missing:
        raise SystemExit(f"Missing pilot images: {sorted(missing)[:5]}")

    client = get_client()
    print(f"Model: {model}")
    print(f"Sending {len(dl)} images ({MAX_WORKERS} at a time)...\n")

    results, done = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(query_one, client, model, paths[r.image_id], r.image_id): r.image_id
            for r in dl.itertuples()
        }
        for f in as_completed(futures):
            results.append(f.result())
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{len(dl)}")

    llm = pd.DataFrame(results).sort_values("image_id").reset_index(drop=True)
    llm.to_csv(OUT_DIR / "pilot_llm.csv", index=False)

    failed = llm[llm.error != ""]
    if len(failed):
        print(f"\n{len(failed)} call(s) failed:")
        for e in failed.error.unique()[:3]:
            print("  ", e)

    pt, ct = llm.prompt_tokens.sum(), llm.completion_tokens.sum()
    ok = (llm.error == "").sum()
    print(f"\nTokens: {pt:,} prompt + {ct:,} completion over {ok} successful calls")
    if ok:
        print(f"Per image: {pt/ok:.0f} prompt + {ct/ok:.0f} completion")
        print("Multiply by your model's per-token price, then by "
              "(test set size x number of configurations) to budget the main run.")

    analyze()


def analyze():
    dl = pd.read_csv(PILOT_DL)
    llm = pd.read_csv(OUT_DIR / "pilot_llm.csv")
    df = dl.merge(llm, on="image_id", how="inner")
    df = df[df.llm_pred.notna()].copy()

    df["llm_correct"] = df.llm_pred == df.label
    df["dl_correct"] = df.dl_pred == df.label
    df["agree"] = df.llm_pred == df.dl_pred
    df.to_csv(OUT_DIR / "pilot_joined.csv", index=False)

    n = len(df)
    llm_acc = df.llm_correct.mean()
    dl_acc = df.dl_correct.mean()
    dis = df[~df.agree]
    dis_rate = len(dis) / n

    print("\n" + "=" * 62)
    print(f"PILOT RESULTS  (n = {n})")
    print("=" * 62)
    print(f"  1. LLM accuracy          {llm_acc:.3f}")
    print(f"  2. DL accuracy           {dl_acc:.3f}")
    print(f"  3. Disagreement rate     {dis_rate:.3f}  ({len(dis)}/{n})")

    if len(dis):
        dl_right = (dis.dl_correct & ~dis.llm_correct).sum()
        llm_right = (dis.llm_correct & ~dis.dl_correct).sum()
        both_wrong = (~dis.dl_correct & ~dis.llm_correct).sum()
        print(f"  4. Within disagreements:")
        print(f"       DL right, LLM wrong    {dl_right:>3}  <- correction opportunity")
        print(f"       LLM right, DL wrong    {llm_right:>3}  <- corruption risk")
        print(f"       both wrong             {both_wrong:>3}")
        print(f"     Ceiling on accuracy gain: +{dl_right/n:.3f}")
        print(f"     Floor if LLM always defers: -{llm_right/n:.3f}")
    else:
        print("  4. No disagreements. Cross-model comparison would never fire.")

    # Premise verifier ceiling: how often is the LLM's coarse call wrong?
    if "llm_premise_flag" in df:
        true_flag = df.label.apply(lambda c: "normal" if c == "Healthy" else "abnormal")
        wrong_premise = (df.llm_premise_flag != true_flag).sum()
        print(f"\n  Premise errors (LLM healthy/abnormal call wrong): "
              f"{wrong_premise}/{n}")
        print("  This bounds what the One-Class Premise Verifier can contribute.")

    print("\nPer-class LLM accuracy:")
    print(df.groupby("label").llm_correct.mean().round(2).to_string())

    if len(dis):
        print("\nDisagreements in full:")
        print(dis[["image_id", "label", "llm_pred", "dl_pred"]].to_string(index=False))

    # Raw material for the NLI held-out set. Labelling stays manual.
    nli = df[["image_id", "label", "llm_pred", "llm_evidence", "llm_explanation"]].copy()
    nli["hypothesis"] = "This leaf shows " + nli.llm_pred + "."
    nli["consistent"] = ""   # fill in by hand: 1 = evidence supports conclusion, 0 = not
    nli.rename(columns={"llm_evidence": "premise"}, inplace=True)
    nli.to_csv(OUT_DIR / "nli_heldout_raw.csv", index=False)
    print(f"\nWrote outputs/nli_heldout_raw.csv ({len(nli)} pairs) — "
          "the 'consistent' column is yours to fill in.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="exact snapshot id, e.g. gpt-4o-2024-11-20")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()

    if a.list_models:
        list_models()
    elif a.analyze:
        analyze()
    elif a.model:
        run(a.model)
    else:
        ap.print_help()
        sys.exit(1)
