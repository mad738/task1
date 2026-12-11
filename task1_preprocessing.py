"""Task 1: Data Cleaning & Preprocessing on the Titanic dataset."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_dataset() -> pd.DataFrame:
    """Load Titanic dataset from disk or Seaborn and save raw CSV locally."""
    raw_path = DATA_DIR / "titanic_raw.csv"
    if raw_path.exists():
        df = pd.read_csv(raw_path)
    else:
        df = sns.load_dataset("titanic")
        df.to_csv(raw_path, index=False)
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print basic dataset shape, data types, and missing value summary."""
    print("=== 1. Dataset Exploration ===")
    print(f"Shape: {df.shape}")
    print("\nData Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    print(pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct}))

    # Visualize missing values
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_nonzero = missing[missing > 0]
    missing_nonzero.plot(kind="bar", color="salmon", ax=ax)
    ax.set_title("Missing Values per Column (Before Cleaning)")
    ax.set_ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "missing_values.png", dpi=150)
    plt.close(fig)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and drop sparse/redundant columns."""
    print("\n=== 2. Handling Missing Values ===")
    cleaned = df.copy()

    # Drop 'deck' (>77% missing) and duplicate/redundant string columns
    cols_to_drop = [c for c in ["deck", "embark_town", "alive", "class", "who"] if c in cleaned.columns]
    cleaned.drop(columns=cols_to_drop, inplace=True)
    print(f"Dropped columns: {cols_to_drop}")

    # Impute numeric 'age' with median (robust to outliers)
    age_median = cleaned["age"].median()
    cleaned["age"] = cleaned["age"].fillna(age_median)
    print(f"Imputed 'age' missing values with median = {age_median:.2f}")

    # Impute categorical 'embarked' with mode
    embarked_mode = cleaned["embarked"].mode()[0]
    cleaned["embarked"] = cleaned["embarked"].fillna(embarked_mode)
    print(f"Imputed 'embarked' missing values with mode = '{embarked_mode}'")

    print("Remaining missing values:", int(cleaned.isnull().sum().sum()))
    return cleaned


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode binary and multi-class categorical features into numeric form."""
    print("\n=== 3. Encoding Categorical Features ===")
    encoded = df.copy()

    # Binary encoding
    encoded["sex"] = encoded["sex"].map({"male": 1, "female": 0})
    for bool_col in ["adult_male", "alone"]:
        if bool_col in encoded.columns:
            encoded[bool_col] = encoded[bool_col].astype(int)

    # One-hot encoding for 'embarked'
    encoded = pd.get_dummies(encoded, columns=["embarked"], prefix="embarked", drop_first=True, dtype=int)
    print("Encoded columns:", encoded.columns.tolist())
    return encoded


def remove_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Visualize outliers with boxplots and remove rows outside 1.5*IQR bounds."""
    print("\n=== 4. Outlier Visualization & Removal (IQR) ===")

    # Boxplots before removal
    fig, axes = plt.subplots(1, len(columns), figsize=(10, 4))
    for ax, col in zip(axes, columns):
        sns.boxplot(y=df[col], ax=ax, color="skyblue")
        ax.set_title(f"{col} (Before)")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "outliers_before.png", dpi=150)
    plt.close(fig)

    filtered = df.copy()
    mask = pd.Series(True, index=filtered.index)
    for col in columns:
        q1 = filtered[col].quantile(0.25)
        q3 = filtered[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        col_mask = (filtered[col] >= lower) & (filtered[col] <= upper)
        print(f"'{col}' IQR bounds: [{lower:.2f}, {upper:.2f}] -> removing {(~col_mask).sum()} outliers")
        mask &= col_mask

    filtered = filtered[mask].reset_index(drop=True)
    print(f"Rows before outlier removal: {len(df)}, after: {len(filtered)}")

    # Boxplots after removal
    fig, axes = plt.subplots(1, len(columns), figsize=(10, 4))
    for ax, col in zip(axes, columns):
        sns.boxplot(y=filtered[col], ax=ax, color="lightgreen")
        ax.set_title(f"{col} (After)")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "outliers_after.png", dpi=150)
    plt.close(fig)

    return filtered


def scale_features(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Standardize numeric features (zero mean, unit variance) and compare with Min-Max."""
    print("\n=== 5. Feature Scaling ===")
    scaled = df.copy()

    std_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()

    std_vals = std_scaler.fit_transform(scaled[numeric_cols])
    minmax_vals = minmax_scaler.fit_transform(scaled[numeric_cols])

    for i, col in enumerate(numeric_cols):
        scaled[f"{col}_std"] = std_vals[:, i]
        scaled[f"{col}_minmax"] = minmax_vals[:, i]

    print("Standardized summary (mean ~ 0, std ~ 1):")
    print(scaled[[f"{c}_std" for c in numeric_cols]].describe().loc[["mean", "std"]].round(3))

    # Plot original vs standardized distributions for 'age' and 'fare'
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(scaled["age_std"], kde=True, ax=axes[0], color="steelblue")
    axes[0].set_title("Standardized Age Distribution")
    sns.histplot(scaled["fare_std"], kde=True, ax=axes[1], color="teal")
    axes[1].set_title("Standardized Fare Distribution")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "scaled_features.png", dpi=150)
    plt.close(fig)

    return scaled


def main() -> None:
    df = load_dataset()
    explore_data(df)
    df_clean = handle_missing_values(df)
    df_encoded = encode_categoricals(df_clean)
    df_no_outliers = remove_outliers_iqr(df_encoded, ["age", "fare"])
    df_final = scale_features(df_no_outliers, ["age", "fare", "sibsp", "parch"])

    out_csv = DATA_DIR / "titanic_cleaned.csv"
    df_final.to_csv(out_csv, index=False)
    print(f"\nSaved cleaned dataset to: {out_csv} (shape={df_final.shape})")
    print(f"Saved plots to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
