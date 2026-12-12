"""Prepare and verify an offline CIC-IDS2017 benchmark split."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit import DAYS, IDENTIFIERS


SPLITS = ("train", "validation", "test")
WEIGHTS = (14, 3, 3)
SEED = 2026
CHUNK = 40_000


def counts(labels, names):
    return {name: int(n) for name, n in zip(names, np.bincount(labels, minlength=len(names)))}


def overlap(keys):
    return {f"{a}/{b}": int(np.intersect1d(keys[a], keys[b]).size)
            for a, b in combinations(SPLITS, 2)}


def fingerprints(values):
    canonical = np.array(values, dtype=np.float64, copy=True)
    canonical[canonical == 0] = 0
    canonical[np.isnan(canonical)] = np.nan
    return pd.util.hash_pandas_object(pd.DataFrame(canonical), index=False).to_numpy()


def sampled(indices, label_ids, capture_ids, target, rng):
    strata = label_ids[indices].astype(np.int32) * 256 + capture_ids[indices]
    ordered = np.argsort(strata, kind="stable")
    _, offsets, sizes = np.unique(strata[ordered], return_index=True, return_counts=True)
    quota = sizes * target
    keep, remainders = np.divmod(quota, len(indices))
    left = target - int(keep.sum())
    priority = np.argsort(-remainders, kind="stable")
    keep[priority[:left]] += 1
    picks = []
    for start, size, count in zip(offsets, sizes, keep):
        group = ordered[start:start + size]
        picks.append(group if count == size else rng.choice(group, count, replace=False))
    return np.sort(indices[np.concatenate(picks)])


def load(archive, original, matrix, labels, captures, rows, label_names):
    names = original["columns"]
    numeric = {name: np.float64 for name in names if name != "Label"}
    files = sorted(original["files"], key=lambda name: (list(DAYS).index(name.split("-")[0]), name))
    position = 0
    medata = {}
    with ZipFile(archive) as source:
        members = {Path(name).name: name for name in source.namelist()
                   if name.lower().endswith(".csv")}
        for code, filename in enumerate(files):
            offset = 0
            with source.open(members[filename]) as stream:
                for frame in pd.read_csv(stream, names=names, header=0, dtype=numeric,
                                         encoding="cp1252", chunksize=CHUNK,
                                         float_precision="round_trip"):
                    size = len(frame)
                    end = position + size
                    clean_label = (frame.pop("Label").str.strip()
                                   .str.replace("ï¿½", "–", regex=False)
                                   .str.replace("â€“", "–", regex=False)
                                   .str.replace("�", "–", regex=False))
                    label_codes = pd.Categorical(clean_label, categories=label_names).codes
                    if (label_codes < 0).any():
                        raise ValueError(f"Unexpected labels in {filename}")
                    matrix[position:end] = frame.to_numpy(dtype=np.float64)
                    labels[position:end] = label_codes
                    captures[position:end] = code
                    rows[position:end] = np.arange(offset + 1, offset + size + 1)
                    position = end
                    offset += size
            entry = original["files"][filename]
            assert offset == entry["rows"]
            medata[code] = {"file": filename, "day": entry["day"], "split": entry["split"]}
            print(f"Read {filename} ({offset:,})", flush=True)
    assert position == len(matrix)
    return medata


def fit(matrix, cols, train):
    params = {"median": [], "mean": [], "scale": []}
    # Columnwise fit avoids materializing an extra full train matrix.
    for col in cols:
        values = matrix[train, col]
        finite = np.isfinite(values)
        median = float(np.median(values[finite]))
        values[~finite] = median
        mean, scale = float(values.mean()), float(values.std())
        params["median"].append(median)
        params["mean"].append(mean)
        params["scale"].append(scale or 1.0)
    return params


def transform(matrix, cols, indices, params):
    block = matrix[indices[:, None], cols]
    clean = np.where(np.isfinite(block), block, params["median"])
    return (clean - params["mean"]) / params["scale"]


def transformed_keys(matrix, cols, indices, params):
    return np.concatenate([
        fingerprints(transform(matrix, cols, indices[start:start+CHUNK], params))
        for start in range(0, len(indices), CHUNK)
    ])


def prepare(archive, original, output, scratch):
    columns = [name for name in original["columns"] if name != "Label"]
    n = original["shape"][0]
    label_names = sorted({name for item in original["files"].values() for name in item["labels"]})
    label_ids = np.empty(n, dtype=np.uint8)
    capture_ids = np.empty(n, dtype=np.uint8)
    rows = np.empty(n, dtype=np.int32)
    matrix = np.memmap(scratch / "raw.bin", dtype=np.float64, mode="w+", shape=(n, len(columns)))
    try:
        sources = load(archive, original, matrix, label_ids, capture_ids, rows, label_names)
        ids = {split: np.flatnonzero(np.isin(capture_ids, [k for k, v in sources.items()
                                                         if v["split"] == split]))
               for split in SPLITS}
        train = ids["train"]
        dropped = {}
        near_constant = {}
        chosen_cols = []
        capture_effect = {}
        for j, name in enumerate(columns):
            values = matrix[train, j]
            finite = np.isfinite(values)
            valid = values[finite]
            if name in IDENTIFIERS:
                dropped[name] = "Capture-specific identifier or port"
            elif name == "Fwd Header Length [column 2]":
                assert original["repeated_column_rows_differing_from_first"][name] == 0
                dropped[name] = "Exact copy of the first Fwd Header Length column"
            elif not len(valid) or valid.min() == valid.max():
                dropped[name] = "Constant among finite values in the training days"
            else:
                chosen_cols.append(j)
                counts_by_value = np.unique(valid, return_counts=True)[1]
                dominant = float(counts_by_value.max() / len(valid))
                if dominant >= 0.999:
                    near_constant[name] = dominant
                # Descriptive train-only association with capture, for shortcut screening.
                group = capture_ids[train][finite]
                group_n = np.bincount(group)
                group_sum = np.bincount(group, weights=valid)
                present = group_n > 0
                center = valid.mean()
                between = np.sum((group_sum[present] / group_n[present] - center) ** 2 * group_n[present])
                total = np.sum((valid - center) ** 2)
                capture_effect[name] = float(between / total)
        cols = np.asarray(chosen_cols)
        names = [columns[j] for j in cols]
        keys = np.empty(n, dtype=np.uint64)
        for start in range(0, n, CHUNK):
            stop = min(start + CHUNK, n)
            block = np.array(matrix[start:stop, cols])
            block[~np.isfinite(block)] = np.nan
            keys[start:stop] = fingerprints(block)
        before = overlap({s: np.unique(keys[i]) for s, i in ids.items()})
        eligible = {}
        seen = np.empty(0, dtype=np.uint64)
        duplicate_stats = {}
        for split in SPLITS:
            pool = ids[split]
            _, first = np.unique(keys[pool], return_index=True)
            unique = pool[np.sort(first)]
            keep = unique[~np.isin(keys[unique], seen)]
            seen = np.union1d(seen, keys[keep])
            eligible[split] = keep
            duplicate_stats[split] = {
                "same_split_extra_rows": len(pool) - len(unique),
                "unique_rows_already_present_in_an_earlier_split": len(unique) - len(keep),
            }
        units = min(len(eligible[s]) // w for s, w in zip(SPLITS, WEIGHTS))
        rng = np.random.default_rng(SEED)
        selected = {s: sampled(eligible[s], label_ids, capture_ids, units*w, rng)
                    for s, w in zip(SPLITS, WEIGHTS)}
        params = fit(matrix, cols, selected["train"])
        # Imputation can create duplicates from previously distinct raw vectors.
        transformed_seen = np.unique(transformed_keys(matrix, cols, selected["train"], params))
        for split in ("validation", "test"):
            pool = eligible[split]
            transformed = transformed_keys(matrix, cols, pool, params)
            _, first = np.unique(transformed, return_index=True)
            first.sort()
            surviving = first[~np.isin(transformed[first], transformed_seen)]
            duplicate_stats[split]["additional_rows_removed_after_transform"] = len(pool) - len(surviving)
            eligible[split] = pool[surviving]
            target = units * WEIGHTS[SPLITS.index(split)]
            if len(surviving) < target:
                raise ValueError(f"Insufficient {split} rows after transformed deduplication.")
            selected[split] = sampled(eligible[split], label_ids, capture_ids, target, rng)
            transformed_seen = np.union1d(transformed_seen, transformed[surviving])
        assert all(np.array_equal(selected[s], np.sort(selected[s])) for s in SPLITS)
        selected_stats = {}
        final_hashes = {}
        final_groups = {}
        for split in SPLITS:
            indices = selected[split]
            print(f"Transform and save {split} ({len(indices):,})", flush=True)
            features = np.empty((len(indices), len(cols)), dtype=np.float64)
            hashed = []
            for start in range(0, len(indices), CHUNK):
                batch = transform(matrix, cols, indices[start:start+CHUNK], params)
                assert np.isfinite(batch).all()
                features[start:start+len(batch)] = batch
                hashed.append(fingerprints(batch))
            final_hashes[split] = np.unique(np.concatenate(hashed))
            final_groups[split] = {sources[int(k)]["day"] for k in np.unique(capture_ids[indices])}
            labels = label_ids[indices]
            class_counts = counts(labels, label_names)
            assert set(np.unique(labels)) == set(np.unique(label_ids[ids[split]]))
            selected_stats[split] = {
                "days": sorted(final_groups[split], key=list(DAYS).index),
                "rows": len(indices), "share": len(indices) / (units * sum(WEIGHTS)),
                "attack_share": 1 - class_counts["BENIGN"] / len(indices),
                "class_counts": class_counts, "eligible_before_subsampling": len(eligible[split]),
                "eligible_class_counts": counts(label_ids[eligible[split]], label_names),
                "rows_omitted_for_ratio": len(eligible[split]) - len(indices),
                "unique_transformed_predictor_vectors_by_hash": len(final_hashes[split]),
            }
            with (output / f"{split}.npz").open("xb") as stream:
                np.savez(stream, X=features, y=(labels != label_names.index("BENIGN")).astype(np.uint8),
                         attack_type_id=labels, capture_id=capture_ids[indices], source_row=rows[indices])
            del features
        after = overlap(final_hashes)
        groups = {f"{a}/{b}": sorted(final_groups[a] & final_groups[b])
                  for a, b in combinations(SPLITS, 2)}
        assert not any(after.values()) and not any(groups.values()), (after, groups)
        assert sum(s["rows"] for s in selected_stats.values()) == units * 20
        return {
            "source": "https://www.unb.ca/cic/datasets/ids-2017.html",
            "seed": SEED, "numpy": np.__version__, "pandas": pd.__version__,
            "raw_audit": original, "feature_names": names, "dropped_feature_reasons": dropped,
            "retained_feature_reason": "Numeric flow measurement. Train-only capture association is reported separately.",
            "near_constant_retained_train": near_constant, "train_capture_eta_squared": capture_effect,
            "label_names": label_names, "capture_ids": sources, "splits": selected_stats,
            "duplicates_removed": duplicate_stats, "capture_day_overlap": groups,
            "predictor_hash_overlap_before_dedup_after_feature_selection": before,
            "predictor_hash_overlap_after_transform": after,
            "transform_fitted_on": "final train", "transform": params,
            "sampling": "Within assigned splits, largest-remainder allocation by capture and original label, then fixed-seed sampling without replacement.",
            "deduplication": "64-bit pandas row hashes on model features, with nonfinite values coalesced. Keep first occurrence within each split, then keep the earliest split for repeats. After fixing the training rows and fitting preprocessing, recheck validation/test pools on the transformed values before selecting final validation/test rows. Labels are excluded from hashes and dedup decisions.",
            "preprocessing": "Replace NaN and infinities with final-train feature medians and standardize using final-train population means and standard deviations. y is 0 for BENIGN and 1 for attacks. Capture and row provenance are separate from X.",
            "limitation": "Capture-day separation can be verified. Original flow/session IDs and timestamps are absent.",
        }
    finally:
        matrix._mmap.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    assert sha256 == "c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928"
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="work-", dir=args.output) as scratch:
        report = prepare(args.archive, json.loads(args.audit.read_text(encoding="utf8")),
                         args.output, Path(scratch))
    report["archive_sha256"] = sha256
    (args.output / "part_a_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
