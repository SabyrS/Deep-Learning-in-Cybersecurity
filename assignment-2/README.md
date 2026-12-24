# DLC Assignment 2 - Operation Night Shift: CNN for phishing URLs and LSTM for log anomalies

Team: Sabyr Sayasatov ([@SabyrS](https://github.com/SabyrS)), Yernar Imakhanov ([@yernarimkhnv](https://github.com/yernarimkhnv))  
Repository: https://github.com/SabyrS/Deep-Learning-in-Cybersecurity (folder `assignment-2/`)

Label in all code: 1 = phishing / anomaly, 0 = legitimate / normal. URLs are used as text only and are never opened.

## Data
The datasets are not in the repository. Download and unzip:

| Dataset | Source | Files used |
|---|---|---|
| PhiUSIIL Phishing URL | https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset | `PhiUSIIL_Phishing_URL_Dataset.csv` |
| Loghub HDFS_v1 (MD5 of the zip `76a24b4d9a6164d543fb275f89773260`) | https://zenodo.org/records/8196385 | `preprocessed/Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` |

Put the files anywhere under `assignment-2/data/raw/` (subfolders are fine), or point to another folder:
```bash
export DLC_A2_DATA=/path/to/raw            # PowerShell: $env:DLC_A2_DATA = "C:\path\to\raw"
```

## Environment
Python 3.12.10 (any version from 3.11 should work). Everything runs on a CPU.
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order
Run each notebook top to bottom. Part 3 needs the files written by Parts 1 and 2.

| # | Notebook | Writes | Time* |
|---|---|---|---|
| 1 | `part1_phishing.ipynb` | `models/cnn_url.pt`, `models/baseline_url.joblib`, `outputs/p1_*.csv`, `outputs/split_manifest_urls.csv.gz`, Fig. 1-3 | about 2.5 min |
| 2 | `part2_logs.ipynb` | `models/rnn_logs.pt`, `models/baseline_logs.joblib`, `outputs/p2_*.csv`, `outputs/split_manifest_blocks.csv.gz`, Fig. 4 | about 2 min |
| 3 | `part3_handover.ipynb` | `outputs/redteam_urls_scored.csv`, `outputs/blocks20_scored.csv`, `outputs/p3_*.csv` | about 20 s |

\* AMD Ryzen 7 260 (8 cores, torch uses 8 threads), 16 GB RAM, Windows 11, no GPU.

```bash
for nb in part1_phishing part2_logs part3_handover; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
```

## Prediction tool
```bash
python predict.py input.csv output.csv
```
`input.csv` needs a column `url` or a column `events` (event IDs such as `E5 E22 E5 E11 E9`). The output has the same rows plus
`score` (0 to 1) and `alert` (0 or 1). `predict.py` needs only the folder `models/`, not the datasets.

## Reproducibility
* Seed 42 everywhere (`common.py`). Splits: `outputs/split_manifest_urls.csv.gz` (`row` = 0-based row of the source CSV) and
  `outputs/split_manifest_blocks.csv.gz` (`BlockId`).
* Every setting, epoch and threshold is chosen on validation. The thresholds are stored inside the model files.
* The seed does not fix the LSTM result: it also depends on the computer and the number of threads. The submitted model was trained
  with 8 threads. With `torch.set_num_threads(4)` before training, the same PC stops earlier and test PR-AUC is 0.9833 instead of 0.9973.
  `outputs/p2_stability.csv` has the validation PR-AUC per epoch for 8, 4, 2 and 1 threads (seed 42) and for seeds 43-46 (4 threads),
  20 epochs each, without early stopping. `outputs/p2_rerun_*.csv` is the run on the second computer.
* Per-row test scores contain dataset rows, so they are written next to the data (`processed/`) and are not committed.

## Files
* `common.py` - paths, seed, metrics, threshold rule. `predict.py` - the tool for new data (stand-alone).
* `redteam_urls.csv` - ten red-team URLs on made-up domains; scored copy in `outputs/redteam_urls_scored.csv`.
