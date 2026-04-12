# Chronic Kidney Disease Detection using KNN

A machine learning project that classifies Chronic Kidney Disease (CKD) from clinical lab data using the K-Nearest Neighbors (KNN) algorithm, with full preprocessing, hyperparameter tuning, and evaluation pipeline.

---

## 📁 Project Structure

```
├── knn1.ipynb                        # Main Jupyter Notebook
├── chronic_kidney_disease_full.arff  # Raw dataset (ARFF format)
├── ckd_cleaned.csv                   # Cleaned/exported dataset
└── README.md                         # Project documentation
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | Apollo Hospitals, Karaikudi, Tamil Nadu, India |
| Collected by | L. Jerlin Rubini, Alagappa University (July 2015) |
| Total Instances | 400 (250 CKD, 150 Not CKD) |
| Total Features | 24 features + 1 class label |
| Numeric Features | 11 |
| Categorical Features | 13 |
| Format | ARFF (Attribute-Relation File Format) |

### Features Overview

| Feature | Full Name | Type |
|---|---|---|
| `age` | Age | Numeric |
| `bp` | Blood Pressure | Numeric |
| `sg` | Specific Gravity | Categorical |
| `al` | Albumin | Categorical |
| `su` | Sugar | Categorical |
| `rbc` | Red Blood Cells | Categorical |
| `pc` | Pus Cell | Categorical |
| `pcc` | Pus Cell Clumps | Categorical |
| `ba` | Bacteria | Categorical |
| `bgr` | Blood Glucose Random | Numeric |
| `bu` | Blood Urea | Numeric |
| `sc` | Serum Creatinine | Numeric |
| `sod` | Sodium | Numeric |
| `pot` | Potassium | Numeric |
| `hemo` | Hemoglobin | Numeric |
| `pcv` | Packed Cell Volume | Numeric |
| `wc` | White Blood Cell Count | Numeric |
| `rc` | Red Blood Cell Count | Numeric |
| `htn` | Hypertension | Categorical |
| `dm` | Diabetes Mellitus | Categorical |
| `cad` | Coronary Artery Disease | Categorical |
| `appet` | Appetite | Categorical |
| `pe` | Pedal Edema | Categorical |
| `ane` | Anemia | Categorical |
| `class` | CKD / Not CKD *(Target)* | Binary |

---

## ⚙️ Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

Or using requirements.txt (if available):

```bash
pip install -r requirements.txt
```

**Core Libraries:**

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_selection import mutual_info_classif
```

---

## 🔄 Pipeline Overview

### Step 1 — Data Loading

A custom ARFF parser loads the dataset without requiring external libraries like `scipy`:

```python
def load_arff_manual(path):
    attributes = []
    data = []
    in_data = False
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            if line.lower().startswith('@attribute'):
                parts = line.split()
                name = parts[1].strip("'\"")
                attributes.append(name)
            elif line.lower().startswith('@data'):
                in_data = True
            elif in_data:
                if ',' in line:
                    row = [x.strip().strip("'").strip('"') for x in line.split(',')]
                    if len(row) == len(attributes):
                        data.append(row)
    return pd.DataFrame(data, columns=attributes)

df = load_arff_manual("chronic_kidney_disease_full.arff")
print("Loaded:", df.shape)
```

---

### Step 2 — Exploratory Data Analysis (EDA)

- Inspected shape, data types, and class distribution
- Identified missing values (represented as `?` in the ARFF file)
- Detected numeric vs. categorical columns automatically:

```python
# Replace '?' with NaN
df = df.replace('?', np.nan)

# Auto-detect numeric columns (>50% values coercible to numeric)
numeric_cols = []
for col in df.columns:
    try_coerce = pd.to_numeric(df[col], errors='coerce')
    if try_coerce.notna().sum() / len(df) > 0.5:
        numeric_cols.append(col)

cat_cols = [c for c in df.columns if c not in numeric_cols + ['class']]
```

- Checked class balance: **250 CKD vs 150 Not CKD**
- Used `mutual_info_classif` to rank feature importance

---

### Step 3 — Data Preprocessing

The preprocessing pipeline handles both numeric and categorical features:

```python
# Numeric: mean imputation + standard scaling
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy="mean")),
    ('scaler', StandardScaler())
])

# Categorical: most-frequent imputation + one-hot encoding
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy="most_frequent")),
    ('onehot', OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, cat_cols)
])
```

**Key steps:**
- Missing values filled (mean for numeric, mode for categorical)
- StandardScaler normalizes numeric features for KNN distance calculations
- OneHotEncoder converts categorical features to binary vectors

---

### Step 4 — Feature Engineering

- Target encoding: `ckd → 1`, `notckd → 0`
- Mutual Information scoring to rank most predictive features:

```python
X_enc = X.copy()
for c in X_enc.columns:
    if X_enc[c].dtype == object:
        X_enc[c] = X_enc[c].astype('category').cat.codes

X_enc = X_enc.fillna(X_enc.median())

mi = mutual_info_classif(X_enc, y)
mi_series = pd.Series(mi, index=X_enc.columns).sort_values(ascending=False)
print(mi_series.head(15))
```

Top contributing features include: `hemo`, `pcv`, `sc`, `rc`, `sg`, `al`, `bu`, `bgr`

---

### Step 5 — Model Training (KNN + GridSearchCV)

- 80/20 stratified train-test split
- 5-fold Stratified Cross-Validation to preserve class balance
- Grid search over key KNN hyperparameters:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

knn_pipeline = Pipeline([
    ('prep', preprocessor),
    ('knn', KNeighborsClassifier())
])

param_grid = {
    'knn__n_neighbors': list(range(1, 26, 2)),   # k = 1, 3, 5, ..., 25
    'knn__weights': ['uniform', 'distance'],
    'knn__p': [1, 2]                              # 1 = Manhattan, 2 = Euclidean
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(knn_pipeline, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("Best CV F1:", grid.best_score_)
```

---

### Step 6 — Accuracy Check & Evaluation

```python
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
```

**Confusion Matrix:**

```python
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not CKD", "CKD"],
            yticklabels=["Not CKD", "CKD"])
plt.title("Confusion Matrix")
plt.show()
```

**Accuracy vs K plot:**

```python
k_values = list(range(1, 26, 2))
scores = []

for k in k_values:
    model = Pipeline([
        ('prep', preprocessor),
        ('knn', KNeighborsClassifier(n_neighbors=k))
    ])
    cv_score = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    scores.append(cv_score.mean())

plt.plot(k_values, scores, marker='o')
plt.xlabel("k value")
plt.ylabel("Cross-Validated Accuracy")
plt.title("Accuracy vs k")
plt.grid(True)
plt.show()
```

---

### Step 7 — Export

```python
df.to_csv("ckd_cleaned.csv", index=False)
print("Saved: ckd_cleaned.csv")
```

---

## 📈 Results Summary

| Metric | Score |
|---|---|
| Accuracy | ~97–99% |
| Precision | High |
| Recall | High |
| F1 Score | Optimized via GridSearchCV |

> Actual scores depend on your random state and best hyperparameters found during GridSearchCV.

---

## 🚀 How to Run

1. Clone or download this repository
2. Place `chronic_kidney_disease_full.arff` in the same directory as `knn1.ipynb`
3. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```
4. Launch Jupyter Notebook:
   ```bash
   jupyter notebook knn1.ipynb
   ```
5. Run all cells from top to bottom

---

## 📌 Notes

- The dataset contains missing values (originally `?`) — handled via imputation
- KNN is sensitive to feature scaling, so `StandardScaler` is applied to all numeric columns
- `stratify=y` in train-test split ensures class imbalance doesn't skew results
- GridSearchCV optimizes on **F1 score** (better metric than accuracy for slightly imbalanced data)

---


