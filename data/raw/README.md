# Raw Data Folder

This project uses the **real, public "Campus Recruitment" dataset from Kaggle**
(NOT synthetic / randomly generated data).

Dataset page:
https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement

## How to get the file

You need a free Kaggle account. Then choose ONE of the options below.

### Option A — Manual download (easiest)
1. Open the dataset link above.
2. Click **Download** (top right).
3. Unzip it and place the CSV file in this folder as:
   `data/raw/Placement_Data_Full_Class.csv`

### Option B — Kaggle CLI (recommended for reproducibility)
```bash
pip install kaggle

# Get your API token from https://www.kaggle.com/settings -> "Create New Token"
# This downloads kaggle.json -> place it at ~/.kaggle/kaggle.json (chmod 600)

kaggle datasets download -d benroshan/factors-affecting-campus-placement -p data/raw --unzip
```

After either option, you should have:
```
data/raw/Placement_Data_Full_Class.csv
```

That's the only file this project expects. Everything downstream
(`src/data_preprocessing.py`, `src/train_model.py`, `app/app.py`) reads from
this exact path.
