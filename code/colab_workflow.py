# -*- coding: utf-8 -*-
"""colab_workflow.py - Google Colab notebook export (originally "Code for RP1.ipynb").

Run log of the HEV-LLM experiments: the order in which the scripts in this
folder were executed on Colab, plus supplementary analyses (standalone DL
classifier benchmark, verification signal overlap for Figure 6, and
Figures S1-S3 of the Supporting Online Material).

Notes
- Lines starting with "!" are Colab shell commands. This file is a notebook
  export and is not meant to be run as a plain Python script.
- Paths assume Google Drive mounted at /content/drive with the project
  folder at MyDrive/RP1.
- Configuration IDs follow the original experiment files: code C5 =
  manuscript C3 (see SOM Table S5).
"""

from google.colab import drive
drive.mount('/content/drive')
!nvidia-smi

!free -g

import sys, torch, torchvision
print(sys.version.split()[0], torch.__version__, torchvision.__version__)

!cp -r /content/drive/MyDrive/RP1/dataset/* /content/data/
!find /content/data -maxdepth 2 -type d -name "Tomato___*" | wc -l

!sed -i 's|OUT_DIR = Path("/content/outputs")|OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")|' /content/train_classifier.py
!sed -i 's|OUT_DIR = Path("/content/outputs")|OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")|' /content/llm_pilot.py
!grep OUT_DIR /content/train_classifier.py | head -1

!python /content/train_classifier.py --stage split 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_split.txt

!python /content/train_classifier.py --stage train 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_train.txt

!python /content/train_classifier.py --stage pilot 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_pilot.txt

import pandas as pd, numpy as np, matplotlib.pyplot as plt
OUT = '/content/drive/MyDrive/RP1/outputs'
cm = pd.read_csv(f'{OUT}/val_confusion_matrix.csv', index_col=0)
classes, counts = list(cm.index), cm.values
norm = counts / counts.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(classes, fontsize=9)
ax.set_xlabel('Predicted label', fontsize=11); ax.set_ylabel('True label', fontsize=11)
for i in range(len(classes)):
    for j in range(len(classes)):
        if counts[i, j] > 0:
            ax.text(j, i, str(counts[i, j]), ha='center', va='center', fontsize=9,
                    color='white' if norm[i, j] > 0.5 else 'black')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label('Proportion of true class', fontsize=10)
ax.set_xticks(np.arange(-.5, len(classes), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(classes), 1), minor=True)
ax.grid(which='minor', color='white', linewidth=1.2)
ax.tick_params(which='minor', bottom=False, left=False)
plt.tight_layout()
plt.savefig(f'{OUT}/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

import os
from google.colab import userdata
os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')

!python /content/llm_pilot.py --model gpt-4.1-2025-04-14 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_llm_gpt41.txt

# ---------------------------------------------------------------------------
# EXPLORATORY: PaDiM premise-verifier runs (not used in the paper).
# These cells ran an earlier script, padim_verifier.py, which was patched in
# place with sed during exploration. It is not included in this repository.
# The PaDiM result reported in Table 3 comes from premise_compare.py
# (--stage oneclass), and the final premise verifier is premise_verifier.py.
# The PaDiM commands below are kept as comments for the record only.
# ---------------------------------------------------------------------------
# !cp /content/drive/MyDrive/RP1/scripts/padim_verifier.py /content/
# !python /content/padim_verifier.py --stage fit 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_fit.txt

# !python /content/padim_verifier.py --stage fit 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_fit.txt

# !python /content/padim_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_calib.txt

!cp /content/drive/MyDrive/RP1/scripts/*.py /content/
!cp -r /content/drive/MyDrive/RP1/dataset/* /content/data/ 2>/dev/null || (mkdir -p /content/data && cp -r /content/drive/MyDrive/RP1/dataset/* /content/data/)
!find /content/data -maxdepth 2 -type d -name "Tomato___*" | wc -l

# !ls -la /content/padim_verifier.py
# !tail -8 /content/padim_verifier.py

# !sed -i 's|ref = self.taps\[LAYERS\[0\]\]|ref = self.taps[LAYERS[1]]|' /content/padim_verifier.py
# !sed -i 's|feats = \[ref\] + \[|feats = [F.interpolate(self.taps[LAYERS[0]], size=ref.shape[-2:], mode="nearest"), ref] + [|' /content/padim_verifier.py
# !sed -i 's|for n in LAYERS\[1:\]|for n in LAYERS[2:]|' /content/padim_verifier.py
# !sed -n '/ref = self.taps/,/return torch.cat/p' /content/padim_verifier.py

# !python /content/padim_verifier.py --stage fit

# !ls -la /content/drive/MyDrive/RP1/outputs/padim/

from google.colab import drive
drive.mount('/content/drive')
!free -g

!cp /content/drive/MyDrive/RP1/scripts/*.py /content/
!mkdir -p /content/data && cp -r /content/drive/MyDrive/RP1/dataset/* /content/data/
!find /content/data -maxdepth 2 -type d -name "Tomato___*" | wc -l

!cd /content && zip -qr /content/drive/MyDrive/RP1/dataset.zip data

# !python /content/padim_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_calib.txt

# !cp /content/drive/MyDrive/RP1/scripts/padim_verifier.py /content/
# !sed -n '/ref = self.taps/,/return torch.cat/p' /content/padim_verifier.py

# !python /content/padim_verifier.py --stage fit 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_fit.txt

# !python /content/padim_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_calib.txt

# !sed -i 's|        m2 = (centred.transpose(-1, -2) @ inv_cov.unsqueeze(1) @ centred)|        tmp = torch.einsum("pij,pbj->pbi", inv_cov, centred.squeeze(-1))\n        m2 = (centred.squeeze(-1) * tmp).sum(-1)|' /content/padim_verifier.py
# !sed -i 's|        dist = m2.squeeze(-1).squeeze(-1).sqrt()|        dist = m2.clamp_min(0).sqrt()|' /content/padim_verifier.py
# !sed -n '/centred = (f - mean)/,/out.append/p' /content/padim_verifier.py

# import pandas as pd
# d = pd.read_csv('/content/drive/MyDrive/RP1/outputs/padim/val_anomaly_scores.csv')
# print(d.groupby('true_state').anomaly_score.describe().round(2).to_string())
# print()
# print(d[d.true_state=='abnormal'].groupby('label').anomaly_score.mean().round(2).sort_values().to_string())

# !cd /content/drive/MyDrive/RP1/outputs/padim && for f in padim_metrics.json val_confusion_matrix_premise.csv val_anomaly_scores.csv padim_config.json; do cp $f ${f%.*}_d550.${f##*.}; done && ls

# !sed -i 's|^N_FEATURES = 550.*|N_FEATURES = 100          # reduced from the paper Rd550 after overfitting check|' /content/padim_verifier.py
# !grep "^N_FEATURES" /content/padim_verifier.py

# !python /content/padim_verifier.py --stage fit 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_fit_d100.txt

# !python /content/padim_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_calib_d100.txt

# import pandas as pd
# d = pd.read_csv('/content/drive/MyDrive/RP1/outputs/padim/val_anomaly_scores.csv')
# print(d.groupby('true_state').anomaly_score.describe().round(2).to_string())
# print()
# print(d[d.true_state=='abnormal'].groupby('label').anomaly_score.mean().round(2).sort_values().to_string())

# !sed -i 's|^N_FEATURES = 100.*|N_FEATURES = 550          # paper Rd550 for WideResNet50-2|' /content/padim_verifier.py
# !grep "^N_FEATURES" /content/padim_verifier.py

# !sed -i 's|^N_FEATURES = 100.*|N_FEATURES = 550          # paper Rd550 for WideResNet50-2|' /content/padim_verifier.py
# !sed -i 's|^LAYERS = ("layer1", "layer2", "layer3")|LAYERS = ("layer2", "layer3")|' /content/padim_verifier.py
# !sed -i 's|    total_ch = 256 + 512 + 1024.*|    total_ch = 512 + 1024|' /content/padim_verifier.py
# !grep -E "^N_FEATURES|^LAYERS" /content/padim_verifier.py
# !grep "total_ch = " /content/padim_verifier.py

# !python /content/padim_verifier.py --stage fit 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_fit_l23.txt

# !python /content/padim_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_padim_calib_l23.txt

# import pandas as pd
# d = pd.read_csv('/content/drive/MyDrive/RP1/outputs/padim/val_anomaly_scores.csv')
# print(d.groupby('true_state').anomaly_score.describe().round(2).to_string())
# print()
# print(d[d.true_state=='abnormal'].groupby('label').anomaly_score.mean().round(2).sort_values().to_string())
# ----------------------------- end of PaDiM exploration -------------------


!cp /content/drive/MyDrive/RP1/scripts/premise_compare.py /content/
!python /content/premise_compare.py --stage features 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_cmp_feat.txt

!python /content/premise_compare.py --stage oneclass 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_cmp_oneclass.txt

!python /content/premise_compare.py --stage supervised 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_cmp_sup.txt

!python /content/premise_compare.py --stage table

!ls -la /content/drive/MyDrive/RP1/outputs/premise_compare/

!cp /content/drive/MyDrive/RP1/scripts/premise_verifier.py /content/
!python /content/premise_verifier.py --stage fit 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_pv_fit.txt

!python /content/premise_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_pv_calib.txt

!python /content/nli_verifier.py --stage build --labels /content/drive/MyDrive/RP1/outputs/nli_heldout_labeled.csv 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_nli_build.txt

!python /content/nli_verifier.py --stage compare 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_nli_compare.txt

!python /content/nli_verifier.py --stage calibrate 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_nli_calib.txt

!python /content/run_experiment.py --config C5 --limit 100 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_smoke_C5.txt

!python /content/run_experiment.py --config C1 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_C1.txt

!python /content/run_experiment.py --config C2 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_C2.txt

!python /content/run_experiment.py --config C5 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_C5.txt

!python /content/run_experiment.py --summarise

import os
from google.colab import userdata
os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')
print("Key loaded:", os.environ['OPENAI_API_KEY'][:8] + "...")

import json
t = json.load(open('/content/drive/MyDrive/RP1/outputs/experiment/trace_C5_limit100.json'))
errs = [r['api_error'] for v in t.values() for r in v if r.get('api_error')]
print(len(errs)); print(errs[:3] if errs else "No API errors recorded in trace")

s = open('/content/run_experiment.py').read()
i = s.find('failed after retries')
print(s[i-500:i+200] if i > 0 else "String not found")

!cp /content/run_experiment.py /content/drive/MyDrive/RP1/scripts/

from google.colab import drive
drive.mount('/content/drive')
!ls /content/drive/MyDrive/RP1/outputs/experiment/

!cp /content/drive/MyDrive/RP1/scripts/analyse_results.py /content/
!python /content/analyse_results.py 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_analysis.txt

!ls /content/drive/MyDrive/RP1/outputs/pilot*

from google.colab import drive
drive.mount('/content/drive')

!pip install -q openai
!cp /content/drive/MyDrive/RP1/scripts/llm_pilot.py /content/
!ls /content/drive/MyDrive/RP1/outputs/pilot_dl.csv /content/drive/MyDrive/RP1/outputs/pilot_images | head -3

import os
from google.colab import userdata
os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')

!grep "^OUT_DIR" /content/llm_pilot.py

s = open('/content/llm_pilot.py').read()
s = s.replace('OUT_DIR = Path("/content/outputs")', 'OUT_DIR = Path("/content/drive/MyDrive/RP1/outputs")')
open('/content/llm_pilot.py','w').write(s)
!grep "^OUT_DIR" /content/llm_pilot.py

!cd /content/drive/MyDrive/RP1/outputs && cp pilot_llm.csv pilot_llm_gpt41.csv && cp pilot_joined.csv pilot_joined_gpt41.csv && ls pilot_*gpt41*

p = '/content/llm_pilot.py'
s = open(p).read()
old = '''            r = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_schema", "json_schema": SCHEMA},
                temperature=0,
                max_tokens=600,
            )'''
new = '''            kwargs = {"model": model, "messages": messages,
                      "response_format": {"type": "json_schema", "json_schema": SCHEMA}}
            if model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
                kwargs["max_completion_tokens"] = 4000
            else:
                kwargs["temperature"] = 0
                kwargs["max_tokens"] = 600
            r = client.chat.completions.create(**kwargs)'''
assert old in s, "Pattern not found"
open(p, 'w').write(s.replace(old, new))
print("patched")

!python /content/llm_pilot.py --model gpt-5.4-2026-03-05 2>&1 | tee /content/drive/MyDrive/RP1/outputs/log_pilot_gpt54.txt

!cd /content/drive/MyDrive/RP1/outputs && cp pilot_llm.csv pilot_llm_gpt54.csv && cp pilot_joined.csv pilot_joined_gpt54.csv && ls pilot_*gpt5*

import pandas as pd, numpy as np, math
OUT = '/content/drive/MyDrive/RP1/outputs'
a = pd.read_csv(f'{OUT}/pilot_joined_gpt41.csv').set_index('image_id').sort_index()
b = pd.read_csv(f'{OUT}/pilot_joined_gpt54.csv').set_index('image_id').sort_index()
common = a.index.intersection(b.index)
ca = (a.loc[common,'llm_pred'] == a.loc[common,'label']).values
cb = (b.loc[common,'llm_pred'] == b.loc[common,'label']).values

n41, n54 = int(ca.sum()), int(cb.sum())
bo = int((ca & ~cb).sum())   # correct with GPT-4.1 only
co = int((~ca & cb).sum())   # correct with GPT-5.4 only
n = bo + co
print(f"n={len(common)}  gpt-4.1 {n41}/{len(common)}  gpt-5.4 {n54}/{len(common)}")
print(f"discordant: 4.1 only {bo}, 5.4 only {co}")

if n == 0:
    p = 1.0; test = "no discordant pairs"
elif n < 25:
    k = min(bo, co)
    p = min(1.0, 2*sum(math.comb(n,i) for i in range(k+1))/2**n); test = "exact binomial"
else:
    stat = (abs(bo-co)-1)**2/n
    p = math.erfc(math.sqrt(stat/2)); test = "chi-square, continuity-corrected"
print(f"McNemar p = {p:.4f}  ({test})")

!ls /content/drive/MyDrive/RP1/outputs/pilot_*.csv

import pandas as pd, numpy as np, math
OUT = '/content/drive/MyDrive/RP1/outputs'
a = pd.read_csv(f'{OUT}/pilot_joined_gpt41.csv').set_index('image_id').sort_index()
b = pd.read_csv(f'{OUT}/pilot_joined_gpt54.csv').set_index('image_id').sort_index()
common = a.index.intersection(b.index)
ca = (a.loc[common,'llm_pred'] == a.loc[common,'label']).values
cb = (b.loc[common,'llm_pred'] == b.loc[common,'label']).values

bo = int((ca & ~cb).sum())
co = int((~ca & cb).sum())
n = bo + co
print(f"n={len(common)}  gpt-4.1 {int(ca.sum())}/{len(common)}  gpt-5.4 {int(cb.sum())}/{len(common)}")
print(f"discordant: 4.1 only {bo}, 5.4 only {co}")

if n == 0:
    p, test = 1.0, "no discordant pairs"
elif n < 25:
    k = min(bo, co)
    p = min(1.0, 2*sum(math.comb(n,i) for i in range(k+1))/2**n)
    test = "exact binomial"
else:
    stat = (abs(bo-co)-1)**2/n
    p = math.erfc(math.sqrt(stat/2))
    test = "chi-square, continuity-corrected"
print(f"McNemar p = {p:.4f}  ({test})")

from google.colab import drive
drive.mount('/content/drive')

import os, json, glob
EXP = '/content/drive/MyDrive/RP1/outputs/experiment'

print('--- files ---')
for f in sorted(os.listdir(EXP)):
    print(f, os.path.getsize(os.path.join(EXP, f)))

# Open one record file to inspect its key structure
cands = sorted(glob.glob(os.path.join(EXP, '*C1*')) +
               glob.glob(os.path.join(EXP, 'records*')) +
               glob.glob(os.path.join(EXP, 'state*')))
print('\n--- candidates ---')
for c in cands:
    print(c)

if cands:
    p = cands[0]
    if p.endswith('.json'):
        d = json.load(open(p))
        print('\n--- type:', type(d))
        if isinstance(d, dict):
            print('top keys:', list(d.keys())[:20])
            for k, v in d.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    print(f'\n{k}[0] keys:', list(v[0].keys()))
                    print(json.dumps(v[0], indent=2, ensure_ascii=False)[:1200])
                    break
        elif isinstance(d, list) and d:
            print('len:', len(d))
            print('item keys:', list(d[0].keys()))
            print(json.dumps(d[0], indent=2, ensure_ascii=False)[:1200])

import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

EXP = '/content/drive/MyDrive/RP1/outputs/experiment'
OUT = '/content/drive/MyDrive/RP1/outputs'

df = pd.read_csv(os.path.join(EXP, 'results_C5.csv'))
print('rows:', len(df))
print('columns:', list(df.columns))
print(df.head(3).to_string())

DL_COL   = 'dl_pred'
TRUE_COL = 'true_label'

sub = df.dropna(subset=[DL_COL, TRUE_COL])
print('n =', len(sub))

acc = accuracy_score(sub[TRUE_COL], sub[DL_COL])
mf1 = f1_score(sub[TRUE_COL], sub[DL_COL], average='macro')

print(f'\nDL classifier alone — held-out test set (n={len(sub)})')
print(f'  accuracy : {acc:.4f}')
print(f'  macro F1 : {mf1:.4f}')
print('\n' + classification_report(sub[TRUE_COL], sub[DL_COL], digits=4))

pd.DataFrame([{'configuration': 'DL classifier alone',
               'strict_accuracy': round(acc, 4),
               'macro_f1': round(mf1, 4),
               'resolved_only_accuracy': round(acc, 4),
               'unresolved_rate': 0.0}]).to_csv(
    os.path.join(OUT, 'dl_alone_test.csv'), index=False)
print('\nsaved -> outputs/dl_alone_test.csv')

bad = df[df['dl_pred'].isna() | df['true_label'].isna()]
print(len(bad))
print(bad[['image_id','true_label','status','dl_pred','premise_signal','n_rounds']].to_string())

c1 = pd.read_csv(os.path.join(EXP, 'results_C1.csv'))
c2 = pd.read_csv(os.path.join(EXP, 'results_C2.csv'))

miss = ['test_01119', 'test_01288']
for name, d in [('C1', c1), ('C2', c2)]:
    if 'dl_pred' in d.columns:
        print(name)
        print(d[d.image_id.isin(miss)][['image_id','true_label','status','dl_pred']].to_string())

fill = c2.set_index('image_id')['dl_pred'].dropna()
full = df.copy()
full['dl_pred'] = full['dl_pred'].fillna(full['image_id'].map(fill))

sub = full.dropna(subset=['dl_pred','true_label'])
print('n =', len(sub))

acc = accuracy_score(sub['true_label'], sub['dl_pred'])
mf1 = f1_score(sub['true_label'], sub['dl_pred'], average='macro')
print(f'DL alone — test set (n={len(sub)})  acc {acc:.4f}  macroF1 {mf1:.4f}')

pd.DataFrame([{'configuration': 'DL classifier alone',
               'n': len(sub),
               'strict_accuracy': round(acc, 4),
               'macro_f1': round(mf1, 4),
               'unresolved_rate': 0.0}]).to_csv(
    os.path.join(OUT, 'dl_alone_test.csv'), index=False)
print('saved')

res = full[full.status == 'resolved']
print(len(res), accuracy_score(res['true_label'], res['dl_pred']))
print((res['final_label'] == res['dl_pred']).all())   # should print True

c2f = c2.copy()
print(c2f.status.value_counts())
r2 = c2f[c2f.status == 'resolved']
print('resolved:', len(r2), len(r2)/len(c2f))
print('resolved-only acc:', accuracy_score(r2['true_label'], r2['final_label']))
print('product:', len(r2)/len(c2f) * accuracy_score(r2['true_label'], r2['final_label']))

import json
for tag in ['C2','C5']:
    d = json.load(open(f'{EXP}/api_failures_{tag}.json'))
    print(tag, type(d), len(d))
    print(json.dumps(d[:2] if isinstance(d, list) else d, indent=2, ensure_ascii=False)[:800])
    print('---')

for tag in ['C2','C5']:
    t = json.load(open(f'{EXP}/trace_{tag}.json'))
    print(tag, type(t), len(t) if hasattr(t,'__len__') else '')
    s = json.dumps(t)[:600]
    print(s)
    print('has api_error:', 'api_error' in json.dumps(t))
    print('---')

for tag in ['C2','C5','C1']:
    t = json.load(open(f'{EXP}/trace_{tag}.json'))
    n_req = sum(len(v) for v in t.values())
    fails = [(k, i, r.get('api_error','')) for k, v in t.items()
             for i, r in enumerate(v) if r.get('api_error')]
    imgs = {k for k, _, _ in fails}
    print(f'{tag}: images in trace {len(t)}, total requests {n_req}, '
          f'failed requests {len(fails)}, images with >=1 failure {len(imgs)}')

c5 = full
res_or_un = c5[c5.status != 'api_failure']
prem_fail = ~res_or_un['premise_match_final'].astype('boolean').fillna(True)
dl_dis = res_or_un['last_llm_label'] != res_or_un['dl_pred']

print('premise mismatch images:', prem_fail.sum())
print('  of which also DL-disagree:', (prem_fail & dl_dis).sum())
print('  premise-only (no DL disagreement):', (prem_fail & ~dl_dis).sum())

t5 = json.load(open(f'{EXP}/trace_C5.json'))
k0 = next(iter(t5))
print(len(t5[k0]), 'rounds for', k0)
print(json.dumps(t5[k0][0], indent=2, ensure_ascii=False))

rows = []
for img, rounds in t5.items():
    for r in rounds:
        rows.append({
            'image_id': img,
            'round': r.get('round'),
            'prem_fail': r.get('premise_match') is False,
            'dl_fail':   r.get('dl_match') is False,
            'nli_fail':  r.get('nli_pass') is False,
        })
R = pd.DataFrame(rows)
print('total rounds:', len(R))

# Check Figure 6A signal counts
print('\n-- signal counts (should match Figure 6A) --')
print('DL disagreement :', R.dl_fail.sum(), '(paper 2802)')
print('premise mismatch:', R.prem_fail.sum(), '(paper 685)')
print('NLI failure     :', R.nli_fail.sum(), '(paper 76)')

# Co-occurrence
print('\n-- co-occurrence within the same round --')
print('premise-fail rounds          :', R.prem_fail.sum())
print('  also DL-fail same round    :', (R.prem_fail & R.dl_fail).sum())
print('  premise-only               :', (R.prem_fail & ~R.dl_fail & ~R.nli_fail).sum())
print('NLI-fail rounds              :', R.nli_fail.sum())
print('  also DL-fail same round    :', (R.nli_fail & R.dl_fail).sum())
print('  NLI-only                   :', (R.nli_fail & ~R.dl_fail & ~R.prem_fail).sum())

# Image level
g = R.groupby('image_id')[['prem_fail','dl_fail','nli_fail']].any()
print('\n-- image level --')
print('images with >=1 DL disagreement          :', g.dl_fail.sum())
print('images with >=1 premise mismatch         :', g.prem_fail.sum())
print('  of which never had DL disagreement     :', (g.prem_fail & ~g.dl_fail).sum())
print('images with >=1 NLI failure              :', g.nli_fail.sum())
print('  of which never had DL disagreement     :', (g.nli_fail & ~g.dl_fail).sum())
print('images with any signal                   :', g.any(axis=1).sum())
print('images with any signal but no DL disagree:', (g.any(axis=1) & ~g.dl_fail).sum())

import json
summary = {
    'table11_reproduced': {'dl': 2802, 'premise': 685, 'nli': 76, 'total_rounds': 4990},
    'round_overlap': {'premise_fail': 685, 'premise_and_dl': 656,
                      'premise_only': 29, 'nli_fail': 76,
                      'nli_and_dl': 36, 'nli_only': 40},
    'image_overlap': {'dl_any': 1607, 'premise_any': 592, 'premise_no_dl': 0,
                      'nli_any': 71, 'nli_no_dl': 3,
                      'any_signal': 1610, 'any_signal_no_dl': 3},
    'llm_rounds': {'C1': 2732, 'C2': 5196, 'C5': 4990},
    'status_counts': {'C2': {'resolved': 1882, 'unresolved': 847, 'api_failure': 3},
                      'C5': {'resolved': 2119, 'unresolved': 611, 'api_failure': 2}},
    'dl_alone_test': {'n': 2732, 'accuracy': 0.9912, 'macro_f1': 0.9891},
    'dl_on_resolved_subset_C5': {'n': 2119, 'accuracy': 0.9939},
}
json.dump(summary, open(f'{OUT}/signal_overlap_summary.json','w'), indent=2)
print('saved -> outputs/signal_overlap_summary.json')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

EXP = '/content/drive/MyDrive/RP1/outputs/experiment'
FIG = '/content/drive/MyDrive/RP1/outputs/figures'
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#898781', '#e1e0d9', '#ffffff'
TEXT_ON = {BLUE: 'white', ORANGE: INK, AQUA: INK}

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.linewidth': 0.8,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
    'axes.labelcolor': INK, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

def load(tag):
    d = pd.read_csv(f'{EXP}/results_{tag}.csv')
    d['final_label'] = d['final_label'].fillna(d['last_llm_label'])
    return d

cfg = {'C1': load('C1'), 'C2': load('C2'), 'C5': load('C5')}

# ---------- Figure S2: outcome composition ----------
labels, correct, incorrect, unres = [], [], [], []
for tag, d in cfg.items():
    n = len(d)
    res = d['status'] == 'resolved'
    ok = res & (d['final_label'] == d['true_label'])
    labels.append({'C1': 'C1\nStandalone LLM',
                   'C2': 'C2\nDL comparison',
                   'C5': 'C5\nComplete'}[tag])
    correct.append(ok.sum() / n * 100)
    incorrect.append((res & ~ok).sum() / n * 100)
    unres.append((~res).sum() / n * 100)
    print(f'{tag}: correct {correct[-1]:.2f}% ({ok.sum()})  '
          f'incorrect {incorrect[-1]:.2f}% ({(res & ~ok).sum()})  '
          f'unresolved+apifail {unres[-1]:.2f}% ({(~res).sum()})')

fig, ax = plt.subplots(figsize=(6.5, 3.0))
y = np.arange(len(labels))
left = np.zeros(len(labels))
series = [('Correct', correct, BLUE, ''),
          ('Incorrect', incorrect, ORANGE, '///'),
          ('Unresolved or API failure', unres, AQUA, '...')]

for name, vals, color, hatch in series:
    ax.barh(y, vals, left=left, height=0.55, color=color, hatch=hatch,
            edgecolor=SURFACE, linewidth=1.6, zorder=3)
    for yi, (v, l) in enumerate(zip(vals, left)):
        if v >= 5:
            ax.text(l + v / 2, yi, f'{v:.1f}', ha='center', va='center',
                    fontsize=8, color=TEXT_ON[color], fontweight='bold', zorder=4)
    left += np.array(vals)

ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_xlim(0, 100)
ax.set_xlabel('Percentage of the 2,732 held-out test images (%)')
ax.invert_yaxis()
ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor=SURFACE, label=n)
                   for n, _, c, h in series],
          loc='lower center', bbox_to_anchor=(0.5, -0.45), ncol=3, frameon=False)
fig.savefig(f'{FIG}/fig2_outcome_composition.png')
plt.show()

# ---------- Figure S3: class-wise accuracy ----------
def class_acc(d):
    ok = (d['status'] == 'resolved') & (d['final_label'] == d['true_label'])
    return ok.groupby(d['true_label']).mean() * 100

a1, a5 = class_acc(cfg['C1']), class_acc(cfg['C5'])
order = a5.sort_values(ascending=False).index
a1, a5 = a1.reindex(order), a5.reindex(order)

fig, ax = plt.subplots(figsize=(6.5, 4.6))
y = np.arange(len(order)); h = 0.38

ax.barh(y + h/2, a1.values, h, label='C1 (standalone LLM)', color=BLUE,
        edgecolor=SURFACE, linewidth=1.2, zorder=3)
ax.barh(y - h/2, a5.values, h, label='C5 (complete architecture)', color=ORANGE,
        hatch='///', edgecolor=SURFACE, linewidth=1.2, zorder=3)

for yi, v in enumerate(a1.values):
    if v < 1:
        ax.text(0.8, yi + h/2, '0', ha='left', va='center',
                fontsize=7, color=MUTED, zorder=4)

ax.set_yticks(y)
ax.set_yticklabels(order, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel('Strict accuracy (%)'); ax.set_xlim(0, 100)
ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc='lower right')
fig.savefig(f'{FIG}/fig3_classwise_accuracy.png')
plt.show()

print()
print(pd.DataFrame({'C1 (%)': a1.round(1), 'C5 (%)': a5.round(1)}).to_string())

import os
print(os.listdir('/content/drive'))



from google.colab import drive
drive.mount('/content/drive')