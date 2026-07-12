# 🎓 MLOps for Job Placement Prediction

An end-to-end machine learning project that predicts whether a student
will be **Placed** or **Not Placed**, based on their academic record,
work experience, and test scores — built with a real MLOps-style
workflow: data pipeline → model training/comparison → Streamlit UI →
Docker containerization.

---

## 📊 Dataset

This project uses the **real, publicly available "Campus Recruitment"
dataset from Kaggle** — no synthetic or randomly generated data is used
anywhere in this project.

- **Source:** [Kaggle - Factors affecting Campus Placement](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement)
- **Size:** 215 student records, 14 columns
- **Target variable:** `status` (`Placed` / `Not Placed`)

| Column | Description |
|---|---|
| `sl_no` | Row index (dropped before training) |
| `gender` | Student's gender (M / F) |
| `ssc_p` | Secondary Education (10th grade) percentage |
| `ssc_b` | 10th grade board (Central / Others) |
| `hsc_p` | Higher Secondary (12th grade) percentage |
| `hsc_b` | 12th grade board (Central / Others) |
| `hsc_s` | 12th grade specialization (Commerce / Science / Arts) |
| `degree_p` | Undergraduate degree percentage |
| `degree_t` | Undergraduate degree type (Sci&Tech / Comm&Mgmt / Others) |
| `workex` | Prior work experience (Yes / No) |
| `etest_p` | Employability test percentage |
| `specialisation` | MBA specialization (Mkt&HR / Mkt&Fin) |
| `mba_p` | MBA percentage |
| `salary` | Salary offered (only present for placed students — **excluded** from model features to avoid data leakage) |
| `status` | **Target** — Placed / Not Placed |

### Downloading the dataset

See [`data/raw/README.md`](data/raw/README.md) for step-by-step
instructions (manual download or Kaggle CLI). In short:

```bash
pip install kaggle
kaggle datasets download -d benroshan/factors-affecting-campus-placement -p data/raw --unzip
```

You should end up with `data/raw/Placement_Data_Full_Class.csv`.

---

## 🗂️ Project Structure

```
student-job-placement-mlops/
├── data/
│   ├── raw/                  # Place the downloaded Kaggle CSV here
│   └── processed/            # Cleaned data saved here after preprocessing
├── src/
│   ├── config.py             # Central paths & constants
│   ├── data_preprocessing.py # Loading, cleaning, preprocessing pipeline
│   ├── eda.py                # Exploratory Data Analysis + plots
│   └── train_model.py        # Trains, compares & saves the best model
├── app/
│   └── app.py                # Streamlit prediction app
├── models/
│   ├── best_model_pipeline.joblib  # Saved trained pipeline (created after training)
│   └── model_metadata.json         # Best model name + metrics
├── reports/
│   ├── figures/               # EDA plots (created after running eda.py)
│   └── model_comparison.csv   # Metrics table for all 3 models
├── tests/
│   └── test_preprocessing.py  # Unit tests for the cleaning/preprocessing logic
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

| Purpose | Tool |
|---|---|
| Data handling | Pandas, NumPy |
| Modeling | Scikit-learn |
| Model persistence | Joblib |
| Web app | Streamlit |
| Containerization | Docker |
| Version control | Git & GitHub |

---

## 🚀 How to Run Locally

### 1. Clone the repo & set up environment
```bash
git clone https://github.com/<your-username>/student-job-placement-mlops.git
cd student-job-placement-mlops
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the dataset
Follow [`data/raw/README.md`](data/raw/README.md) so that
`data/raw/Placement_Data_Full_Class.csv` exists.

### 3. Run Exploratory Data Analysis
```bash
python -m src.eda
```
This prints dataset info to the console and saves plots to `reports/figures/`.

### 4. Preprocess the data (optional standalone step)
```bash
python -m src.data_preprocessing
```
Saves a cleaned CSV to `data/processed/cleaned_data.csv`.

### 5. Train and compare models
```bash
python -m src.train_model
```
This will:
- Train Logistic Regression, Decision Tree, and Random Forest
- Print accuracy / precision / recall / F1 / ROC-AUC for each
- Save a comparison table to `reports/model_comparison.csv`
- Save the **best** model (highest F1-score) to `models/best_model_pipeline.joblib`

### 6. Launch the Streamlit app
```bash
streamlit run app/app.py
```
Open the URL shown in your terminal (usually `http://localhost:8501`).

### 7. Run tests
```bash
pytest tests/
```

---

## 🐳 Running with Docker

Build the image:
```bash
docker build -t job-placement-app .
```

Run the container:
```bash
docker run -p 8501:8501 job-placement-app
```

Then visit **http://localhost:8501** in your browser.

> Note: the model must be trained (step 5 above) **before** building the
> Docker image, since the Dockerfile copies `models/` into the image.

---

## 🧠 Modeling Approach

1. **Preprocessing pipeline** (`ColumnTransformer`):
   - Numeric features → median imputation + `StandardScaler`
   - Categorical features → most-frequent imputation + `OneHotEncoder`
2. **Train/test split:** 80/20, stratified on the target to preserve class balance.
3. **Models compared:** Logistic Regression, Decision Tree, Random Forest.
4. **Model selection metric:** F1-score (balances precision and recall — a
   sensible default here since misclassifying either class has a real cost:
   a false "Placed" gives a student false confidence, a false "Not Placed"
   is discouraging and inaccurate).
5. **Leakage avoidance:** the `salary` column is dropped entirely before
   training, since it's only known *after* a student is placed and would
   let the model "cheat."
6. The entire pipeline (preprocessing + classifier) is saved as **one**
   joblib artifact, so the Streamlit app can call `.predict()` directly
   on raw form input without re-implementing any preprocessing logic.

Exact metric values depend on the run and are saved to
`reports/model_comparison.csv` after training.

---

## 👤 Author

**Gokul M**
B.Tech, AI & Data Science — Karpagam College of Engineering, Coimbatore
[GitHub](https://github.com/Gokulm29) · [LinkedIn](https://www.linkedin.com/in/gokul-m-0505a4279)

---

## 📄 License

This project is released under the MIT License. The dataset itself is
subject to its own license/terms on Kaggle — please review the dataset
page before redistributing it.
"# MLOps-for-Job-Placement-Prediction" 
