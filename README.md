# 🎓 MLOps for Job Placement Prediction

A machine learning project that predicts whether a student will be **Placed** or **Not Placed**, based on academic record, work experience and test scores. It covers the path from raw data to a Dockerized Streamlit web app.

---

## 📌 Problem Statement

Placement teams and students often learn about placement risk late. This project gives an early, data-based signal from a student's profile. It is a **binary classification** problem.

> This is an educational demo, not a guarantee of any real-world outcome.

---

## 📊 Dataset

[Kaggle: Factors Affecting Campus Placement](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement), 215 student records.

| Column | Description | Used as |
|---|---|---|
| `ssc_p` | 10th grade percentage | Numerical feature |
| `hsc_p` | 12th grade percentage | Numerical feature |
| `degree_p` | Degree percentage | Numerical feature |
| `etest_p` | Employability test percentage | Numerical feature |
| `mba_p` | MBA percentage | Numerical feature |
| `gender` | M / F | Categorical feature |
| `ssc_b` | 10th board | Categorical feature |
| `hsc_b` | 12th board | Categorical feature |
| `hsc_s` | 12th stream | Categorical feature |
| `degree_t` | Degree type | Categorical feature |
| `workex` | Work experience | Categorical feature |
| `specialisation` | MBA specialization | Categorical feature |
| `status` | Placed / Not Placed | **Target** |
| `salary` | Offered salary | Dropped (data leakage) |
| `sl_no` | Row number | Dropped |

---

## 🔄 End-to-End Workflow

```
Raw CSV → EDA → Cleaning → Preprocessing → Cross-validation
        → Model selection → Saved pipeline → Streamlit app → Docker
```

### 1. Exploratory Data Analysis (`src/eda.py`)
Prints data structure, summary statistics, missing values and class balance. Saves plots to `reports/figures/`.

| Target balance | Correlation heatmap |
|---|---|
| ![Target balance](reports/figures/target_balance.png) | ![Correlation heatmap](reports/figures/correlation_heatmap.png) |

### 2. Data Cleaning (`src/data_preprocessing.py`)
- Drop the row number (`sl_no`)
- Remove duplicate rows
- Drop `salary`, because it is known only after placement
- Encode the target: `Not Placed` = 0, `Placed` = 1

### 3. Preprocessing
A scikit-learn `ColumnTransformer`:
- **Numerical:** median imputation, then `StandardScaler`
- **Categorical:** most-frequent imputation, then `OneHotEncoder`

It sits inside the model pipeline, so it is fitted only on training data.

### 4. Training and Model Selection (`src/train_model.py`)
- Stratified 80/20 split: 172 training and 43 test records
- Three models: Logistic Regression, Decision Tree, Random Forest
- Stratified 5-fold cross-validation on the training data
- The model with the highest average F1-score is selected
- The test set is not used to choose the model

### 5. Results

| Model | CV F1 (mean ± std) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** ✅ | **89.3% ± 3.9** | 86.0% | 92.9% | 86.7% | 89.7% | 93.8% |
| Random Forest | 87.3% ± 5.5 | 86.0% | 87.5% | 93.3% | 90.3% | 93.1% |
| Decision Tree | 84.6% ± 6.9 | 74.4% | 77.1% | 90.0% | 83.1% | 61.3% |

Accuracy, precision, recall, F1 and ROC-AUC are test set results.

**Reading the results:** Logistic Regression had the best cross-validation average. Random Forest scored slightly higher F1 on the test set. The gap is small and the dataset is small, so neither is clearly superior. Always predicting "Placed" would give about 82% F1 on this test set.

### 6. Model Saving
Preprocessing and model are saved together in `models/best_model_pipeline.joblib`. Scores are saved in `models/model_metadata.json` and `reports/model_comparison.csv`.

### 7. Web App (`app/app.py`)
- **Home page:** project overview, data, workflow and model comparison
- **Prediction page:** enter a profile, get the result and class probabilities

---

## 🗂️ Project Structure

```
├── .streamlit/config.toml     # App theme
├── app/app.py                 # Streamlit app
├── data/
│   ├── raw/                   # Put the Kaggle CSV here
│   └── processed/             # Cleaned data
├── models/                    # Saved pipeline and metadata
├── reports/                   # Plots and model comparison
├── src/
│   ├── config.py              # Paths and constants
│   ├── data_preprocessing.py  # Cleaning and preprocessing
│   ├── eda.py                 # Exploratory analysis
│   └── train_model.py         # Training and selection
├── tests/test_preprocessing.py
├── Dockerfile
└── requirements.txt
```

---

## ⚙️ Tech Stack

Python 3.14 · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit · Docker

---

## 🚀 Run Locally

### 1. Clone and set up
```bash
git clone https://github.com/Gokulm29/MLOps-for-Job-Placement-Prediction.git
cd MLOps-for-Job-Placement-Prediction
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add the dataset
Download it as described in [`data/raw/README.md`](data/raw/README.md), so that `data/raw/Placement_Data_Full_Class.csv` exists. The app runs without it, using the saved model. EDA and training need it.

### 3. Run the pipeline
```bash
python -m src.eda
python -m src.data_preprocessing
python -m src.train_model
```

### 4. Start the app
```bash
streamlit run app/app.py
```
Open `http://localhost:8501`.

### 5. Run tests
```bash
pip install pytest
python -m pytest tests/
```

---

## 🐳 Run with Docker

```bash
docker build -t placement-app .
docker run -p 8501:8501 placement-app
```
Open `http://localhost:8501`.

---

## ⚠️ Limitations
- Small dataset (215 records) with a 43-record test set
- Data comes from one source, so results may not apply to other colleges
- `gender` is a model input; fairness has not been evaluated, so do not use this for real decisions about students

## 🔮 Future Improvements
- CI with GitHub Actions
- Experiment tracking with MLflow
- Hyperparameter tuning
- Explainability and fairness analysis
- Public deployment

---

## 👤 Author

**Gokul M** · [GitHub](https://github.com/Gokulm29) · [LinkedIn](https://www.linkedin.com/in/gokul-m-0505a4279)
