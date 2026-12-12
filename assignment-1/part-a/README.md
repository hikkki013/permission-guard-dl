# Assignment 1, Part A: CIC-IDS2017 data audit

The archive contains 2,830,743 flow records and 79 columns, including the original attack-type label. The prepared benchmark contains 2,031,300 rows and 66 numeric predictors. The target is binary. Original labels and capture provenance are available separately for error analysis.

| Class | Train (Mon–Wed) | Validation (Thu) | Test (Fri) |
|---|---:|---:|---:|
| BENIGN | 1,219,039 | 302,707 | 220,962 |
| Bot | 0 | 0 | 904 |
| DDoS | 0 | 0 | 81,648 |
| DoS GoldenEye | 10,286 | 0 | 0 |
| DoS Hulk | 172,809 | 0 | 0 |
| DoS Slowhttptest | 5,228 | 0 | 0 |
| DoS slowloris | 5,385 | 0 | 0 |
| FTP-Patator | 5,933 | 0 | 0 |
| Heartbleed | 11 | 0 | 0 |
| Infiltration | 0 | 33 | 0 |
| PortScan | 0 | 0 | 1,181 |
| SSH-Patator | 3,219 | 0 | 0 |
| Web Attack – Brute Force | 0 | 1,341 | 0 |
| Web Attack – Sql Injection | 0 | 19 | 0 |
| Web Attack – XSS | 0 | 595 | 0 |
| **Total** | **1,421,910** | **304,695** | **304,695** |
| **Share of final rows** | **70%** | **15%** | **15%** |
| **Attack share within split** | **14.27%** | **0.65%** | **27.48%** |

| Overlap check | Train / Validation | Train / Test | Validation / Test |
|---|---:|---:|---:|
| Shared capture days | 0 | 0 | 0 |
| Shared unique predictor hashes before deduplication | 22,403 | 23,061 | 17,003 |
| Shared unique predictor hashes in saved arrays | 0 | 0 | 0 |

## Cleaning and leakage checks

- The raw audit found 1,358 NaN cells, 4,376 positive-infinite cells, zero negative-infinite cells, 8 globally constant predictors, 4 nonconstant columns at least 99.9% zero among finite entries, and 308,381 repeated full records beyond their first occurrence, counted by hash. [Raw audit](audit.json)
- Excluded the destination port, the identical second copy of `Fwd Header Length`, and 10 predictors constant on the training days. The strongest remaining training-capture association was `Fwd IAT Std` (η² = 0.118). Its capture association warrants checking in Part D. It measures flow timing and was retained, as were the other numeric flow measurements that survived filtering. The report lists the decision for every column, capture association for retained predictors, and the two retained training predictors with at least 99.9% of finite values equal to their most frequent value. [Prepared-data audit](part_a_report.json)
- Days are assigned first. The script removes repeat predictor hashes, prioritizing earlier splits, then samples within each assigned capture and source class with seed 2026. Exact 70/15/15 is calculated over the final subset. Before cleaning, the same day assignment gives 58.94/16.21/24.84.
- Median imputation and standardization are fitted on the final train rows only. A second overlap check after transformation catches vectors made identical by imputation. The final holdouts have no repeated predictor hashes. Within train, 45 vectors coincide after imputation; they remain in the training set and never cross into the holdouts.
- The archive lacks timestamps and original flow/session IDs. Group independence is checked at the capture-day level. Matching predictor hashes detect identical feature vectors, which are not necessarily the same underlying flow. The benchmark removes many repeated patterns: PortScan drops from 158,930 source rows to 1,851 eligible rows and 1,181 sampled test rows. Per-attack results should include support counts. Friday tests transfer to different attack scenarios; course-required model stress tests and error analysis follow in Part D.

## Reproduce locally

Use Python 3.12 and obtain `MachineLearningCSV.zip` from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html). For this run, the original archive was obtained from a [public mirror](https://huggingface.co/datasets/Mireu-Lab/CIC-IDS/commit/ab4a10050a2a5c3a9b36c126a409f1898a589059). Its ZIP entries passed CRC checks and the preparation script verifies the archived SHA-256.

```sh
python -m pip install -r requirements.txt
python audit.py /path/to/MachineLearningCSV.zip raw_audit_run.json
python prepare_part_a.py /path/to/MachineLearningCSV.zip raw_audit_run.json prepared
python verify_part_a.py prepared
```

The command creates `train.npz`, `validation.npz`, `test.npz`, and `part_a_report.json` inside the new output directory. Allow about 3 GB of free space for the intermediate memory-mapped array and final datasets. The [Excel summary](Assignment1_PartA_Split.xlsx) is included for review.

Dataset citation: Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP, 2018.

AI assistance: Codex helped implement the pipeline, inspect the rubric, and verify the generated arrays and workbook. Reported counts come from the offline data and were checked against saved artifacts.
