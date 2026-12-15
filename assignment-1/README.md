# DLC Assignment 1 - Leakage-free data preparation and MLP-based intrusion detection

Team: Sabyr Sayasatov ([@SabyrS](https://github.com/SabyrS)), Ernar ([@yernarimkhnv](https://github.com/yernarimkhnv))  
Repository: https://github.com/SabyrS/Deep-Learning-in-Cybersecurity (folder `assignment-1/`)  

## Data
1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   (folder `CIC-IDS-2017/CSVs`). Do **not** use `GeneratedLabelledFlows.zip` or the PCAPs.
2. Check the archive and extract it:
   ```bash
   mkdir -p data/raw && mv MachineLearningCSV.zip MachineLearningCSV.md5 data/raw/
   cd data/raw && md5sum -c MachineLearningCSV.md5 && unzip MachineLearningCSV.zip && cd ../..
   ```
   The eight CSVs must end up in `data/raw/MachineLearningCVE/`. Another location can be given with
   `export CICIDS_DIR=/path/to/MachineLearningCVE`.
3. The dataset is never committed (`data/` is in `.gitignore`).

Peak RAM on the full data is about 4 GB (notebooks 01 and 04). Low RAM (< 8 GB): `export SAMPLE_FRAC=0.5` keeps 50 % of each file (fixed seed). If you use it, say so in the report.

## Environment
Python 3.11–3.13 (tested on 3.13). torch 2.15 needs Python ≥ 3.11.
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order
Run the notebooks top to bottom, in this order (each one reads what the previous one saved):

| # | Notebook | Tasks | Writes |
|---|----------|-------|--------|
| 1 | `01_audit_and_splits.ipynb` | 1, 2 | `outputs/audit_table.csv`, `outputs/split_manifest.csv.gz`, `outputs/split_info.json`, `data/processed/*` |
| 2 | `02_baselines_and_mlp.ipynb` | 3, 4 | models, `outputs/search_*.csv`, `outputs/mlp_seeds.csv`, `outputs/train_info.json` |
| 3 | `03_evaluation.ipynb` | 5 | `outputs/table_*.csv`, `outputs/test_results_per_model.csv`, figures |
| 4 | `04_leakage_experiment.ipynb` | 6 | `outputs/table_naive_vs_clean.csv` |

Headless run:
```bash
for nb in 01_audit_and_splits 02_baselines_and_mlp 03_evaluation 04_leakage_experiment; do
  jupyter nbconvert --to notebook --execute --inplace $nb.ipynb
done
```

## Reproducibility
* Seeds: `SEED = 42` for NumPy, scikit-learn and the data split; MLP seeds `42, 43, 44` (`common.py`).
* The split can be rebuilt from `outputs/split_manifest.csv.gz` (`day`, `src_row` = 0-based data row in the source CSV,
  `split`).
* The test set is read in exactly one cell (notebook 03, section 5.2).

## Hardware and run time
Each notebook was run by the team member who wrote it, on their own computer (CPU only, no GPU).
Times are wall-clock for a full top-to-bottom run on the full data (`SAMPLE_FRAC=1.0`).

| | Sabyr's PC | Ernar's PC |
|---|---|---|
| CPU | AMD Ryzen 7 260, 8 cores / 16 threads | Intel Core i7-8550U, 4 cores / 8 threads |
| RAM | 16 GB | 8 GB |
| OS | Windows 11 Pro, Python 3.12.10 | `<...>` |
| Notebook 01 (Tasks 1–2) | 1 min 12 s | - |
| Notebook 02 (Tasks 3–4) | - | `<... min>` |
| Notebook 03 (Task 5) | - | `<... min>` |
| Notebook 04 (Task 6) | `<... min>` | - |

## Files
* `common.py` - paths, seeds, data loading, label repair, row hashing, metrics, threshold rule.
* `outputs/` - tables, figures and the split manifest used in the report.
