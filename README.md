# Task 1: Data Cleaning & Preprocessing

AI & ML Internship — Elevate Labs

## Objective
Clean and prepare raw tabular data (Titanic dataset) for machine learning by handling missing values, encoding categorical features, removing outliers, and scaling numerical features.

## Tools Used
- Python 3
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn (`StandardScaler`, `MinMaxScaler`)

## Project Structure
```
task1-data-cleaning-preprocessing/
├── data/
│   ├── titanic_raw.csv        # Raw Titanic dataset (891 rows, 15 columns)
│   └── titanic_cleaned.csv    # Cleaned & preprocessed dataset (721 rows, 19 columns)
├── outputs/
│   ├── missing_values.png     # Missing value counts before cleaning
│   ├── outliers_before.png    # Boxplots of age & fare before IQR filtering
│   ├── outliers_after.png     # Boxplots of age & fare after IQR filtering
│   └── scaled_features.png    # Standardized distributions of age & fare
├── task1_preprocessing.py     # Main preprocessing pipeline
├── requirements.txt
└── README.md
```

## What Was Done
1. **Exploration:** Loaded the Titanic dataset (`(891, 15)`), inspected data types, and identified missing values (`deck`: 77.22%, `age`: 19.87%, `embarked`: 0.22%, `embark_town`: 0.22%).
2. **Missing Value Handling:**
   - Dropped `deck` (sparse) and redundant columns (`embark_town`, `alive`, `class`, `who`).
   - Imputed `age` with the median (`28.00`) and `embarked` with the mode (`'S'`), reducing missing values to `0`.
3. **Categorical Encoding:**
   - Binary-encoded `sex` (`male`: 1, `female`: 0), `adult_male`, and `alone`.
   - One-hot encoded `embarked` (`embarked_Q`, `embarked_S` with `drop_first=True`).
4. **Outlier Removal (IQR):**
   - Visualized `age` and `fare` with boxplots before and after filtering.
   - Removed 66 `age` outliers (outside `[2.50, 54.50]`) and 116 `fare` outliers (outside `[-26.72, 65.63]`), resulting in `721` rows.
5. **Feature Scaling:**
   - Applied both `StandardScaler` (`mean ~ 0`, `std ~ 1`) and `MinMaxScaler` to `age`, `fare`, `sibsp`, and `parch`.

## How to Run
```bash
pip install -r requirements.txt
python task1_preprocessing.py
```
