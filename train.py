"""Train and evaluate an autoencoder on Android permission vectors."""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F


SPLITS = ("train", "validation", "test")
SEEDS = (11, 22, 33)
PERMISSIONS = [
    "perm_ACCESS_FINE_LOCATION",
    "perm_CAMERA",
    "perm_RECORD_AUDIO",
    "perm_READ_CONTACTS",
    "perm_SEND_SMS",
    "perm_READ_CALENDAR",
    "perm_ACCESS_COARSE_LOCATION",
    "perm_POST_NOTIFICATIONS",
]


def synthetic_data():
    rng = random.Random(2026)
    profiles = {"maps": (0, 6), "messaging": (2, 3), "calculator": ()}
    rows = {split: [] for split in SPLITS}
    for split, size in zip(SPLITS, (1200, 400, 400)):
        for index in range(size):
            category = rng.choice(tuple(profiles))
            bits = [int(rng.random() < 0.04) for _ in PERMISSIONS]
            for position in profiles[category]:
                bits[position] = int(rng.random() < 0.9)
            # Camera and SMS are each possible, but only injected anomalies pair them.
            bits[1] = bits[4] = 0
            if rng.random() < 0.4:
                bits[rng.choice((1, 4))] = 1
            label = int(index % 5 == 0)
            if label:
                bits[1] = bits[4] = 1
            rows[split].append((category, label, bits))
    return PERMISSIONS, rows


def read_data(path):
    rows = {split: [] for split in SPLITS}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        permissions = [name for name in headers if name.startswith("perm_")]
        if len(set(headers)) != len(headers) or not permissions or not {
            "split", "category", "label"
        }.issubset(headers):
            raise ValueError("Expected unique columns split, category, label, and perm_*.")
        for row in reader:
            values = [row[name] for name in permissions]
            if (
                row["split"] not in rows
                or not (row["category"] or "").strip()
                or any(value not in ("0", "1") for value in [row["label"], *values])
            ):
                raise ValueError(f"Invalid split, category or binary value on line {reader.line_num}.")
            rows[row["split"]].append(
                (row["category"].strip(), int(row["label"]), list(map(int, values)))
            )
    return permissions, rows


def prepare(rows):
    categories = sorted({cat for cat, label, _ in rows["train"] if label == 0})
    category_index = {name: index for index, name in enumerate(categories)}
    tensors = {}
    for split, records in rows.items():
        if {label for _, label, _ in records} != {0, 1}:
            raise ValueError(f"{split} must contain both normal and anomalous examples.")
        if any(cat not in category_index for cat, _, _ in records):
            raise ValueError(f"{split} contains a category absent from normal training examples.")
        tensors[split] = (
            torch.tensor([bits for _, _, bits in records], dtype=torch.float32),
            torch.tensor([category_index[cat] for cat, _, _ in records]),
            torch.tensor([label for _, label, _ in records], dtype=torch.bool),
        )
    return categories, tensors


def metrics(scores, labels, threshold):
    flagged = scores >= threshold
    tp = int((flagged & labels).sum())
    fp = int((flagged & ~labels).sum())
    fn = int((~flagged & labels).sum())
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / int((~labels).sum()),
    }


def select_threshold(scores, labels):
    candidates = sorted(scores.unique().tolist())
    candidates.append(candidates[-1] + 1)

    def rank(threshold):
        report = metrics(scores, labels, threshold)
        return report["f1"], -report["false_positive_rate"], threshold

    return max(candidates, key=rank)


def evaluate(score, data):
    val_bits, val_category, val_labels = data["validation"]
    test_bits, test_category, test_labels = data["test"]
    threshold = select_threshold(score(val_bits, val_category), val_labels)
    return {
        "threshold": threshold,
        **metrics(score(test_bits, test_category), test_labels, threshold),
    }


def rule_score(bits, groups, labels, category_count):
    frequencies = []
    for category in range(category_count):
        normal = bits[(groups == category) & ~labels]
        frequencies.append((normal.sum(0) + 1) / (len(normal) + 2))
    costs = -torch.stack(frequencies).log()
    return lambda inputs, group_ids: (inputs * costs[group_ids]).sum(dim=1)


class PermissionAutoencoder(nn.Module):
    def __init__(self, permission_count, category_count, use_category):
        super().__init__()
        self.category_count = category_count
        self.use_category = use_category
        input_width = permission_count + (category_count if use_category else 0)
        latent_width = max(1, min(8, permission_count // 2))
        self.network = nn.Sequential(
            nn.Linear(input_width, 32), nn.ReLU(),
            nn.Linear(32, latent_width),
            nn.Linear(latent_width, 32), nn.ReLU(),
            nn.Linear(32, permission_count),
        )

    def forward(self, bits, groups):
        if self.use_category:
            category = F.one_hot(groups, self.category_count).to(bits.dtype)
            bits = torch.cat((bits, category), dim=1)
        return self.network(bits)

    @torch.no_grad()
    def score(self, bits, groups):
        logits = self(bits, groups)
        return F.binary_cross_entropy_with_logits(logits, bits, reduction="none").mean(1)


def fit(data, permission_count, category_count, use_category, seed, epochs):
    torch.manual_seed(seed)
    model = PermissionAutoencoder(permission_count, category_count, use_category)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    bits, groups, labels = data["train"]
    bits, groups = bits[~labels], groups[~labels]
    for _ in range(epochs):
        for batch in torch.randperm(len(bits)).split(64):
            optimizer.zero_grad()
            logits = model(bits[batch], groups[batch])
            loss = F.binary_cross_entropy_with_logits(logits, bits[batch])
            loss.backward()
            optimizer.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    torch.set_num_threads(1)
    try:
        permissions, rows = read_data(args.csv) if args.csv else synthetic_data()
        categories, data = prepare(rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "data": "local_csv" if args.csv else "synthetic",
        "split_sizes": {name: len(records) for name, records in rows.items()},
        "epochs": args.epochs,
        "category_rule": evaluate(rule_score(*data["train"], len(categories)), data),
    }
    for name, use_category in (("autoencoder", True), ("no_category_ablation", False)):
        trials = []
        for seed in SEEDS:
            model = fit(data, len(permissions), len(categories), use_category, seed, args.epochs)
            trial = evaluate(model.score, data)
            trials.append({"seed": seed, **trial})
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "permissions": permissions,
                    "categories": categories,
                    "use_category": use_category,
                    "threshold": trial["threshold"],
                },
                args.out / f"{name}-{seed}.pt",
            )
        results[name] = {
            "trials": trials,
            "mean": {key: mean(trial[key] for trial in trials) for key in trials[0]
                     if key not in ("seed", "threshold")},
        }
    report = json.dumps(results, indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
