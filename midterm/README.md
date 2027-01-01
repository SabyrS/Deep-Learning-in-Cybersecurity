# Research project, Midterm: Do log sequences beat event counts under distribution shift?

Team: Sabyr Sayasatov ([@SabyrS](https://github.com/SabyrS)), Yernar Imakhanov ([@yernarimkhnv](https://github.com/yernarimkhnv))

One notebook, `midterm_baseline.ipynb`, covers the data and split (Step 2), the two baselines (Step 3) and the leakage audit (Step 5).
Label: 1 = anomaly, 0 = normal.

| Notebook section | Content | Responsible |
|---|---|---|
| 1, 2 | Research question, data, cleaning, split by time, leakage checks | Sabyr |
| 3, 4 | Logistic regression and MLP, error analysis, leakage audit | Yernar |

## Data
Download `HDFS_v1.zip` from https://zenodo.org/records/8196385 (187 MB, MD5 `76a24b4d9a6164d543fb275f89773260`, CC BY 4.0).
Do not unzip it. Put it in `midterm/data/raw/`, or point to its folder:
```bash
export HDFS_DIR=/path/to/folder        # PowerShell: $env:HDFS_DIR = "C:\path\to\folder"
```

## Run
Python 3.12.10, CPU only, about 1.5 minutes on an AMD Ryzen 7 260 with 16 GB RAM.
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace midterm_baseline.ipynb
```

## The split is frozen
`split/split_index.csv` holds `BlockId`, `split`, `y` for the 18,363 cleaned blocks. **The Endterm uses exactly this file.**
The notebook builds the split again on every run and stops if it differs from the file.
SHA-256: `b6579c1055f1ed2081bf008678631c1246c7278868615a8fc1fc469c007e375f`

## Files
* `outputs/*.csv` - every table of the report, `outputs/fig*.png` - the figures.
* Timing columns change a little between runs; all other numbers are fixed by the seeds and by using one torch thread.
