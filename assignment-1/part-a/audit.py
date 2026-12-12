"""Audit the CIC-IDS2017 MachineLearningCSV archive without extracting it."""

import argparse
import csv
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


DAYS = {
    "Monday": "train", "Tuesday": "train", "Wednesday": "train",
    "Thursday": "validation", "Friday": "test",
}
IDENTIFIERS = {"Flow ID", "Source IP", "Destination IP", "Source Port",
               "Destination Port", "Timestamp", "Protocol"}


def chronological_options(files):
    day_order = list(DAYS)
    total = sum(entry["rows"] for entry in files.values())
    options = []
    for left, right in combinations(range(1, len(day_order)), 2):
        groups = (day_order[:left], day_order[left:right], day_order[right:])
        entries = [[entry for entry in files.values() if entry["day"] in days]
                   for days in groups]
        rows = [sum(entry["rows"] for entry in group) for group in entries]
        shares = [100 * count / total for count in rows]
        if all(any("BENIGN" in entry["labels"] for entry in group)
               and any(label != "BENIGN" for entry in group for label in entry["labels"])
               for group in entries):
            options.append({
                "days_train_validation_test": groups,
                "percent_train_validation_test": [round(share, 4) for share in shares],
                "total_percentage_point_error": round(
                    sum(abs(share - target) for share, target in zip(shares, (70, 15, 15))), 4
                ),
            })
    return sorted(options, key=lambda option: option["total_percentage_point_error"])


def read_zip(archive):
    files = {}
    feature_hashes = {split: [] for split in DAYS.values()}
    record_hashes = []
    missing, positive_inf, negative_inf = Counter(), Counter(), Counter()
    minima, maxima, zeros, finite_counts = {}, {}, Counter(), Counter()
    header = None
    repeated_headers = {}
    repeated_column_comparisons = Counter()
    with ZipFile(archive) as source:
        for member in sorted(source.namelist()):
            if not member.lower().endswith(".csv") or member.startswith("__MACOSX/"):
                continue
            filename = Path(member).name
            day = filename.split("-", 1)[0]
            split = DAYS[day]
            with source.open(member) as stream:
                raw = next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
            observed = Counter(name.strip() for name in raw)
            normalized = [name.strip() for name in raw]
            names = []
            occurrences = Counter()
            for name in normalized:
                occurrences[name] += 1
                names.append(name if occurrences[name] == 1 else f"{name} [column {occurrences[name]}]")
            repeated_headers[filename] = {name: count for name, count in observed.items() if count > 1}
            if header is None:
                header = names
            if names != header or len(set(names)) != len(names) or "Label" not in names:
                raise ValueError(f"Invalid or inconsistent header in {member}")
            features = [name for name in names if name != "Label"]
            model_features = [name for name in features if name not in IDENTIFIERS]
            labels = Counter()
            with source.open(member) as stream:
                chunks = pd.read_csv(
                    stream, header=0, names=names, encoding="cp1252", chunksize=40_000,
                    dtype={name: "float64" for name in features}, float_precision="round_trip",
                )
                for frame in chunks:
                    frame["Label"] = (frame["Label"].str.strip()
                                      .str.replace("ï¿½", "–", regex=False)
                                      .str.replace("â€“", "–", regex=False)
                                      .str.replace("�", "–", regex=False))
                    if frame["Label"].isna().any() or frame["Label"].eq("").any():
                        raise ValueError(f"Missing label in {member}")
                    labels.update(frame["Label"].value_counts().to_dict())
                    for name in features:
                        base, separator, _ = name.partition(" [column ")
                        if separator:
                            left, right = frame[base], frame[name]
                            repeated_column_comparisons[name] += int(
                                (~(left.eq(right) | (left.isna() & right.isna()))).sum()
                            )
                    for name in features:
                        values = frame[name].to_numpy(copy=False)
                        missing[name] += int(np.isnan(values).sum())
                        positive_inf[name] += int(np.isposinf(values).sum())
                        negative_inf[name] += int(np.isneginf(values).sum())
                        finite = values[np.isfinite(values)]
                        if finite.size:
                            finite_counts[name] += int(finite.size)
                            zeros[name] += int((finite == 0).sum())
                            minima[name] = min(minima.get(name, np.inf), float(finite.min()))
                            maxima[name] = max(maxima.get(name, -np.inf), float(finite.max()))
                    frame[features] = frame[features].mask(frame[features].eq(0), 0.0)
                    record_hashes.append(pd.util.hash_pandas_object(frame, index=False).to_numpy())
                    vectors = frame[model_features]
                    feature_hashes[split].append(pd.util.hash_pandas_object(vectors, index=False).to_numpy())
            files[filename] = {
                "day": day, "split": split, "rows": sum(labels.values()),
                "labels": dict(labels), "headers_trimmed": sum(a != b for a, b in zip(raw, normalized)),
            }
    if not header or set(DAYS) != {entry["day"] for entry in files.values()}:
        raise ValueError("Archive does not contain CSV files for all five capture days.")

    total = sum(entry["rows"] for entry in files.values())
    splits = {}
    for split in feature_hashes:
        entries = [entry for entry in files.values() if entry["split"] == split]
        labels = sum((Counter(entry["labels"]) for entry in entries), Counter())
        rows = sum(labels.values())
        splits[split] = {
            "days": sorted({entry["day"] for entry in entries}),
            "rows": rows, "percent_of_rows": round(100 * rows / total, 4),
            "attack_percent": round(100 * (rows - labels["BENIGN"]) / rows, 4),
            "labels": dict(labels),
        }
    group_overlap = {}
    feature_overlap = {}
    split_names = list(splits)
    unique_hashes = {name: np.unique(np.concatenate(values)) for name, values in feature_hashes.items()}
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            key = f"{left}/{right}"
            group_overlap[key] = sorted(set(splits[left]["days"]) & set(splits[right]["days"]))
            feature_overlap[key] = int(np.intersect1d(unique_hashes[left], unique_hashes[right],
                                                      assume_unique=True).size)
    units = min(splits[name]["rows"] // weight
                for name, weight in (("train", 14), ("validation", 3), ("test", 3)))
    return {
        "shape": [total, len(header)],
        "columns": header,
        "repeated_raw_headers_by_file": {name: counts for name, counts in repeated_headers.items() if counts},
        "repeated_column_rows_differing_from_first": dict(repeated_column_comparisons),
        "identifier_like_columns_present": sorted(set(header) & IDENTIFIERS),
        "identifier_like_columns_absent": sorted(IDENTIFIERS - set(header)),
        "files": files,
        "proposed_split": splits,
        "chronological_options_with_both_binary_classes": chronological_options(files),
        "exact_70_15_15_subset_target_counts_before_cleaning": {
            "train": units * 14, "validation": units * 3, "test": units * 3,
        },
        "capture_day_overlap": group_overlap,
        "cross_split_distinct_predictor_hashes": feature_overlap,
        "predictor_hash_audit_excluded_columns": sorted(set(header) & (IDENTIFIERS | {"Label"})),
        "duplicate_rows_beyond_first_by_hash": int(total - np.unique(np.concatenate(record_hashes)).size),
        "missing_by_column": {name: count for name, count in missing.items() if count},
        "positive_inf_by_column": {name: count for name, count in positive_inf.items() if count},
        "negative_inf_by_column": {name: count for name, count in negative_inf.items() if count},
        "constant_among_finite_values": [name for name in minima if minima[name] == maxima[name]],
        "nonconstant_at_least_99_9_percent_zero_among_finite": [
            name for name in minima if minima[name] != maxima[name]
            and zeros[name] / finite_counts[name] >= 0.999
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = read_zip(args.archive)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
        output.write("\n")
