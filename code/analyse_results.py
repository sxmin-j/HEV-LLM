"""
Analysis of the finished configuration runs.

    python analyse_results.py

Reads results_C*.csv from the experiment directory and writes the tables and
figures the Results section needs. No GPU and no API calls.

One correction is applied here. run_experiment.py computed correction and
corruption rates against each configuration's own round-0 prediction, but
Section 2.5.1 defines them against the standalone C1 baseline. Because repeated
API calls are not perfectly deterministic, those two references differ
slightly (C1 0.4114 vs C2 0.4165 vs C5 0.4151 initial accuracy). This script
recomputes both rates against the actual C1 result, per image, and reports
the self-referenced version alongside for transparency.
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN_DIR = Path("/content/drive/MyDrive/RP1/outputs/experiment")
FIG_DIR = Path("/content/drive/MyDrive/RP1/outputs/figures")
CONFIGS = ["C1", "C2", "C5"]

CLASSES = [
    "Bacterial Spot", "Early Blight", "Healthy", "Late Blight", "Leaf Mold",
    "Septoria Leaf Spot", "Spider Mites", "Target Spot",
    "Tomato Mosaic Virus", "Tomato Yellow Leaf Curl Virus",
]
LABELS = {"C1": "C1\nStandalone LLM",
          "C2": "C2\n+ DL comparison",
          "C5": "C5\nComplete"}


def load():
    runs = {}
    for c in CONFIGS:
        p = RUN_DIR / f"results_{c}.csv"
        if not p.exists():
            print(f"  {c}: not found, skipping")
            continue
        df = pd.read_csv(p).set_index("image_id").sort_index()
        df["correct"] = (df.final_label == df.true_label) & (df.status == "resolved")
        runs[c] = df
        print(f"  {c}: {len(df)} images, {df.correct.sum()} correct")
    return runs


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


# ------------------------------------------------------------------ table

def comparison_table(runs):
    base = runs["C1"]
    rows = []
    for c, df in runs.items():
        common = base.index.intersection(df.index)
        b, d = base.loc[common], df.loc[common]
        base_wrong, base_right = ~b.correct, b.correct

        resolved = d.status == "resolved"
        row = {
            "configuration": c,
            "n": len(df),
            "accuracy_strict": float(d.correct.mean()),
            "macro_f1_strict": macro_f1(d.true_label,
                                        d.final_label.where(resolved)),
            "accuracy_resolved_only": float(
                (d.loc[resolved, "final_label"]
                 == d.loc[resolved, "true_label"]).mean()) if resolved.any() else np.nan,
            "unresolved_rate": float((d.status == "unresolved").mean()),
            # Section 2.5.1 definitions: referenced to the C1 baseline.
            "correction_rate": float((base_wrong & d.correct).sum()
                                     / max(1, int(base_wrong.sum()))),
            "corruption_rate": float((base_right & ~d.correct).sum()
                                     / max(1, int(base_right.sum()))),
            "retry_trigger_rate": float((d.n_retries > 0).mean()),
            "mean_retries": float(d.n_retries.mean()),
            "dl_adoption_rate": float(d.adopted_dl_label.dropna().mean())
                if d.adopted_dl_label.notna().any() else np.nan,
            "initial_llm_accuracy": float(
                (d.initial_llm_label == d.true_label).mean()),
        }
        rows.append(row)

    tab = pd.DataFrame(rows)
    tab.to_csv(RUN_DIR / "results_table.csv", index=False)

    print("\n" + "=" * 92)
    print("CONFIGURATION COMPARISON  (correction/corruption referenced to C1)")
    print("=" * 92)
    cols = ["configuration", "accuracy_strict", "macro_f1_strict",
            "accuracy_resolved_only", "unresolved_rate",
            "correction_rate", "corruption_rate", "dl_adoption_rate"]
    show = tab[cols].copy()
    for c in cols[1:]:
        show[c] = show[c].round(4)
    print(show.to_string(index=False))
    return tab


# ------------------------------------------------------------------ McNemar

def mcnemar(a, b):
    """Two-sided McNemar on paired correctness. Exact when discordants are few."""
    b_only = int((a & ~b).sum())   # a correct, b wrong
    c_only = int((~a & b).sum())   # a wrong, b correct
    n = b_only + c_only
    if n == 0:
        return {"b": 0, "c": 0, "statistic": np.nan, "p_value": 1.0,
                "test": "no discordant pairs"}
    if n < 25:
        k = min(b_only, c_only)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
        return {"b": b_only, "c": c_only, "statistic": np.nan,
                "p_value": float(p), "test": "exact binomial"}
    stat = (abs(b_only - c_only) - 1) ** 2 / n
    # Survival function of chi-square with 1 df.
    p = math.erfc(math.sqrt(stat / 2))
    return {"b": b_only, "c": c_only, "statistic": float(stat),
            "p_value": float(p), "test": "chi-square, continuity-corrected"}


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def significance(runs):
    pairs = [("C1", "C2"), ("C1", "C5"), ("C2", "C5")]
    rows = []
    for x, y in pairs:
        if x not in runs or y not in runs:
            continue
        common = runs[x].index.intersection(runs[y].index)
        a = runs[x].loc[common, "correct"].values
        b = runs[y].loc[common, "correct"].values
        r = mcnemar(a, b)
        r.update({"comparison": f"{x} vs {y}", "n_paired": len(common),
                  f"acc_{x}": float(a.mean()), f"acc_{y}": float(b.mean()),
                  "accuracy_difference": float(b.mean() - a.mean())})
        rows.append(r)

    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_value.values)
    df["significant_0.05"] = df.p_holm < 0.05
    df.to_csv(RUN_DIR / "mcnemar_tests.csv", index=False)

    print("\n" + "=" * 92)
    print("PAIRED McNEMAR TESTS  (Holm-adjusted)")
    print("=" * 92)
    for r in rows:
        i = rows.index(r)
        print(f"  {r['comparison']}:  b={r['b']} (first only correct), "
              f"c={r['c']} (second only correct)")
        print(f"     accuracy {r['accuracy_difference']:+.4f}   "
              f"p={r['p_value']:.3e}   p_Holm={df.p_holm[i]:.3e}   "
              f"{r['test']}")
    return df


# ------------------------------------------------------------------ feedback

def feedback_breakdown(config="C5"):
    p = RUN_DIR / f"trace_{config}.json"
    if not p.exists():
        return None
    trace = json.loads(p.read_text())
    counts = {"premise mismatch": 0, "evidence-conclusion: neutral": 0,
              "evidence-conclusion: contradiction": 0, "DL label disagreement": 0}
    rounds = []
    for recs in trace.values():
        for r in recs:
            rounds.append(r.get("round", 0))
            if r.get("all_passed", True):
                continue
            if r.get("premise_match") is False:
                counts["premise mismatch"] += 1
            if r.get("nli_pass") is False:
                ft = r.get("nli_failure")
                key = ("evidence-conclusion: contradiction"
                       if ft == "contradiction" else "evidence-conclusion: neutral")
                counts[key] += 1
            if r.get("dl_match") is False:
                counts["DL label disagreement"] += 1

    df = pd.DataFrame({"feedback_type": list(counts), "count": list(counts.values())})
    df["share_of_failures"] = (df["count"] / max(1, df["count"].sum())).round(4)
    df.to_csv(RUN_DIR / f"feedback_breakdown_{config}.csv", index=False)

    print("\n" + "=" * 60)
    print(f"FEEDBACK TYPES TRIGGERING REANALYSIS ({config})")
    print("=" * 60)
    print(df.to_string(index=False))
    return df


# ------------------------------------------------------------------ figures

def figures(runs, tab):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Accuracy and macro F1 across configurations.
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(tab))
    w = 0.38
    ax.bar(x - w / 2, tab.accuracy_strict, w, label="Accuracy",
           color="#3b6ea5", edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, tab.macro_f1_strict, w, label="Macro F1",
           color="#9fc0e0", edgecolor="black", linewidth=0.5)
    for i, (a, f) in enumerate(zip(tab.accuracy_strict, tab.macro_f1_strict)):
        ax.text(i - w / 2, a + 0.012, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, f + 0.012, f"{f:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(c, c) for c in tab.configuration], fontsize=9)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "configuration_performance.png", dpi=300,
                bbox_inches="tight")
    plt.close()

    # Outcome composition: correct, incorrect, unresolved.
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    correct, wrong, unres = [], [], []
    for c in tab.configuration:
        d = runs[c]
        correct.append(float(d.correct.mean()))
        unres.append(float((d.status == "unresolved").mean()))
        wrong.append(1 - correct[-1] - unres[-1])
    ax.barh(range(len(tab)), correct, color="#4a8a4a", edgecolor="black",
            linewidth=0.5, label="Correct")
    ax.barh(range(len(tab)), wrong, left=correct, color="#c96a6a",
            edgecolor="black", linewidth=0.5, label="Incorrect")
    ax.barh(range(len(tab)), unres, left=np.array(correct) + np.array(wrong),
            color="#b0b0b0", edgecolor="black", linewidth=0.5, label="Unresolved")
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels([c.replace("\n", " ") for c in
                        [LABELS.get(c, c) for c in tab.configuration]], fontsize=9)
    ax.set_xlabel("Proportion of test images", fontsize=11)
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, -0.32))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "outcome_composition.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Per-class accuracy, C1 against C5.
    if "C5" in runs:
        fig, ax = plt.subplots(figsize=(9, 5))
        c1 = runs["C1"].groupby("true_label").correct.mean().reindex(CLASSES)
        c5 = runs["C5"].groupby("true_label").correct.mean().reindex(CLASSES)
        y = np.arange(len(CLASSES))
        ax.barh(y - 0.2, c1, 0.4, label="C1 standalone LLM",
                color="#c0c0c0", edgecolor="black", linewidth=0.5)
        ax.barh(y + 0.2, c5, 0.4, label="C5 complete architecture",
                color="#3b6ea5", edgecolor="black", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(CLASSES, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy", fontsize=11)
        ax.set_xlim(0, 1)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.3, linewidth=0.6)
        ax.set_axisbelow(True)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "per_class_accuracy.png", dpi=300, bbox_inches="tight")
        plt.close()

        pd.DataFrame({"class": CLASSES, "C1": c1.values,
                      "C5": c5.values}).to_csv(
            RUN_DIR / "per_class_accuracy.csv", index=False)

    # Retry distribution.
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, colour in zip([x for x in tab.configuration if x != "C1"],
                         ["#9fc0e0", "#3b6ea5"]):
        vc = runs[c].n_retries.value_counts(normalize=True).sort_index()
        ax.plot(vc.index, vc.values, marker="o", label=c, color=colour)
    ax.set_xlabel("Number of reanalysis attempts", fontsize=11)
    ax.set_ylabel("Proportion of test images", fontsize=11)
    ax.set_xticks([0, 1, 2])
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "retry_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nFigures written to {FIG_DIR}")


if __name__ == "__main__":
    print("Loading runs:")
    runs = load()
    if "C1" not in runs:
        raise SystemExit("C1 baseline is required for the referenced rates.")
    tab = comparison_table(runs)
    significance(runs)
    feedback_breakdown("C5")
    feedback_breakdown("C2")
    figures(runs, tab)
    print(f"\nTables written to {RUN_DIR}")
