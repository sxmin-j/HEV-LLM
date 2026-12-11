# HEV-LLM: Heterogeneous External Verification for Multimodal LLM Reliability

Code and experiment records for the paper *"HEV-LLM: Evaluating Heterogeneous External Verification for Multimodal LLM Reliability in Visual Classification."*

GPT-4.1 (`gpt-4.1-2025-04-14`) classifies PlantVillage tomato leaf images (10 classes, 2,732 held-out test images) and is checked by three external verifiers:

| Verifier | Model | Script |
|---|---|---|
| Domain-Specific DL Classifier | ResNet50 (ImageNet-pretrained, fine-tuned) | `train_classifier.py` |
| One-Class DL Premise Verifier | WideResNet50-2, layer2+3, 550 channels, GAP + 5-NN | `premise_verifier.py` |
| Evidence-Conclusion Consistency Verifier | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (NLI) | `nli_verifier.py` |

## Configuration IDs (read this first)

The code and result files use the original experiment IDs. The manuscript renumbers them.

| Manuscript | Code / result files | Verification enabled |
|---|---|---|
| C1 | C1 | None (LLM alone) |
| C2 | C2 | DL-label comparison |
| C3 | **C5** | DL-label comparison, premise, NLI |

`run_experiment.py` also defines C3 (premise only) and C4 (NLI only). These were **not run** and are not reported in the paper.

## Repository layout

```
code/
  train_classifier.py   Dataset split (70/15/15, seed 42) and ResNet50 training
  premise_compare.py    Comparison of candidate premise verifiers (Table 3)
  premise_verifier.py   Final one-class premise verifier (fit + threshold calibration)
  llm_pilot.py          Pilot comparison of multimodal LLMs on 100 images
  nli_verifier.py       NLI model comparison and threshold calibration
  run_experiment.py     Main experiment: inference, verification, reanalysis (C1, C2, C5)
  analyse_results.py    Metrics, McNemar tests, tables and figures
  colab_workflow.py     Colab notebook export: execution order and supplementary analyses
data/                   Split, labels and NLI pairs (see SOM Table S7)
                        nli_heldout_labeled.csv = manually labeled NLI source data
results/                Per-image results and inference-round traces (see SOM Table S7)
```

## Environment

All experiments ran on Google Colab with Google Drive mounted at `/content/drive`. Scripts were copied to `/content/` and run there. Images are read from `/content/data/`, and outputs are written to `/content/outputs/` or `/content/drive/MyDrive/RP1/outputs/`, depending on the script. To run elsewhere, edit the path constants (`DATA_ROOT`, `OUT_DIR`) at the top of each script.

Main dependencies: `torch`, `torchvision`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `Pillow`, `openai`.

The OpenAI API key is read from Colab Secrets (`OPENAI_API_KEY`). No key is stored in this repository.

## Dataset

PlantVillage (tomato subset, 10 classes). The images are not redistributed here. Download them from the original PlantVillage source and place the `Tomato___*` class folders under `DATA_ROOT` (`/content/data/` by default).

## Execution order

The order below follows `colab_workflow.py`.

```bash
python train_classifier.py --stage split        # creates and seals split.csv
python train_classifier.py --stage train
python train_classifier.py --stage pilot
python llm_pilot.py --model gpt-4.1-2025-04-14
python premise_compare.py --stage features
python premise_compare.py --stage oneclass
python premise_compare.py --stage supervised
python premise_compare.py --stage table
python premise_verifier.py --stage fit
python premise_verifier.py --stage calibrate
python nli_verifier.py --stage build --labels data/nli_heldout_labeled.csv
python nli_verifier.py --stage compare
python nli_verifier.py --stage calibrate
python run_experiment.py --config C5 --limit 100   # smoke test
python run_experiment.py --config C1
python run_experiment.py --config C2
python run_experiment.py --config C5
python run_experiment.py --summarise
python analyse_results.py
```

## Notes

- **GPT-5.4 pilot:** `llm_pilot.py` was run for GPT-5.4 (`gpt-5.4-2026-03-05`) after a small in-notebook patch, because that model does not accept `temperature` or `max_tokens`. The request used `max_completion_tokens=4000` with no temperature. The patch is recorded in `colab_workflow.py`.
- **PaDiM exploration:** `colab_workflow.py` contains commented-out runs of an earlier exploratory script (`padim_verifier.py`) that is not included. The PaDiM row in Table 3 comes from `premise_compare.py --stage oneclass`.
- **NLI labels:** `data/nli_heldout_labeled.csv` holds 100 pilot LLM outputs (from `llm_pilot.py`) with consistency labels assigned manually by the author. `nli_verifier.py --stage build` turns them into the 200 development and calibration pairs in `data/nli_pairs.csv`.
- **Correction and corruption rates:** `analyse_results.py` recomputes them against the C1 baseline, per image, as defined in Section 2.5.1.
- **Non-determinism:** repeated API calls at temperature 0 are not perfectly deterministic, so re-running the experiment may give slightly different numbers.
