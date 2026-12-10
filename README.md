# Permission Guard DL

A reproducible deep learning experiment for Android permission auditing. The research question is whether a category-aware autoencoder flags atypical permission combinations more effectively than a category-based rule on the same holdout examples.

## Run the experiment

Use Python 3.11 or 3.12. The default run generates synthetic data and trains on CPU.

```sh
python -m venv .venv
# Activate the environment: .venv\Scripts\Activate.ps1 on Windows PowerShell
# or source .venv/bin/activate on Linux/macOS.
python -m pip install -r requirements.txt
python train.py
```

Training produces `runs/metrics.json` and a PyTorch checkpoint for each seed. Each checkpoint contains the model weights, feature names, categories, and the threshold selected for that model. The experiment reports precision, recall, F1, and false-positive rate across three training seeds on a fixed split.

## Data and evaluation

- The included generator creates fictional examples for maps, messaging, and calculators. It injects uncommon pairs of permissions with individually ordinary frequencies. The labels describe synthetic anomalies.
- Models train on normal examples. Each threshold is selected using labeled validation examples, and metrics are calculated on the separate test split. The comparison includes a rule that scores permissions by their frequency within a category, and an ablation that removes category context from the autoencoder.
- A real-data experiment needs authorized, precomputed permission features and independently established labels. The script reads a local CSV via `python train.py --csv data/features.csv`. Use columns `split,category,label,perm_<name>,...`. Splits are `train`, `validation`, and `test`; labels are `0` (normal) or `1` (anomalous); permission values are binary. Every split needs both classes and every category must appear among normal training rows. Prepare the splits before running the script and keep versions or duplicates of the same app in one split.
- The output measures anomaly detection under the selected labels and dataset. Accuracy on the synthetic demo provides a pipeline check and cannot establish effectiveness on real apps. Unusual permissions can have legitimate uses.
