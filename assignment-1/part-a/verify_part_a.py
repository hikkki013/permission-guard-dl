"""Independently check the saved arrays against the Part A report."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from prepare_part_a import CHUNK, SPLITS, counts, fingerprints


root = Path(sys.argv[1])
report = json.loads((root / "part_a_report.json").read_text(encoding="utf8"))
keys = {}
captures = {}
for split in SPLITS:
    entry = report["splits"][split]
    with np.load(root / f"{split}.npz", allow_pickle=False) as data:
        x, y, labels, codes, rows = (data[k] for k in
                                    ("X", "y", "attack_type_id", "capture_id", "source_row"))
    assert x.shape == (entry["rows"], len(report["feature_names"]))
    assert len(x) == len(y) == len(labels) == len(codes) == len(rows)
    assert np.array_equal(y, labels != report["label_names"].index("BENIGN"))
    assert counts(labels, report["label_names"]) == entry["class_counts"]
    assert np.array_equal(np.unique(y), [0, 1])
    captures[split] = set()
    for code in np.unique(codes):
        source = report["capture_ids"][str(code)]
        source_rows = rows[codes == code]
        assert source["split"] == split and (source_rows[1:] > source_rows[:-1]).all()
        assert source_rows.min() >= 1
        assert source_rows.max() <= report["raw_audit"]["files"][source["file"]]["rows"]
        captures[split].add(source["day"])
    result = []
    for start in range(0, len(x), CHUNK):
        block = x[start:start+CHUNK]
        assert np.isfinite(block).all()
        result.append(fingerprints(block))
    keys[split] = np.unique(np.concatenate(result))
    assert len(keys[split]) == entry["unique_transformed_predictor_vectors_by_hash"]
    print(f"{split}: {len(x):,} rows, {len(x)-len(keys[split]):,} repeated transformed rows", flush=True)
    del x, block

for a, b in combinations(SPLITS, 2):
    assert not captures[a] & captures[b]
    assert not np.intersect1d(keys[a], keys[b], assume_unique=True).size
assert [report["splits"][s]["share"] for s in SPLITS] == [0.70, 0.15, 0.15]
print("Saved data verified: exact 70/15/15, zero day and predictor overlap.")
