"""
preprocess.py

Usage:
    python src/preprocess.py

This script:
 - loads data/startup_data.csv
 - infers or derives a binary label column (_mapped_label)
 - runs simple EDA summaries and saves them to model/eda/
 - creates feature engineering (log funding, years_since_founding if possible)
 - builds sklearn preprocessing pipeline (impute+scale + impute+onehot)
 - splits into train/test (stratified) and saves CSVs
 - saves preprocessing artifacts needed for training and frontend:
     - model/preprocessor.pkl
     - model/feature_order.json
     - model/num_stats.json
     - model/cat_lists.json
"""

import os
import json
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib

warnings.filterwarnings("ignore")
SEED = 42

# Paths (relative to project root)
DATA_CSV = os.path.join("data", "startup_data.csv")
MODEL_DIR = os.path.join("model")
EDA_DIR = os.path.join(MODEL_DIR, "eda")
ARTIFACT_PREPROCESSOR = os.path.join(MODEL_DIR, "preprocessor.pkl")
ARTIFACT_FEATURE_ORDER = os.path.join(MODEL_DIR, "feature_order.json")
ARTIFACT_NUM_STATS = os.path.join(MODEL_DIR, "num_stats.json")
ARTIFACT_CAT_LISTS = os.path.join(MODEL_DIR, "cat_lists.json")
TRAIN_CSV = os.path.join("data", "train_data.csv")
TEST_CSV = os.path.join("data", "test_data.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(os.path.join("data"), exist_ok=True)


def load_data(path=DATA_CSV):
    print(f"Loading data from {path} ...")
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    return df


def infer_or_map_label(df):
    """
    Try to find a target column. If found, map its values to binary 0/1.
    If not found, try to derive from status-like text columns (contains 'acquir','ipo','exit','operating', etc).
    Returns df with new column '_mapped_label'.
    """
    likely_names = ['success', 'status', 'outcome', 'target', 'y', 'label', 'is_success', 'failed', 'exit', 'stage']
    candidate_labels = []

    # find columns that look binary or match common names
    for col in df.columns:
        low = col.lower()
        if low in likely_names:
            candidate_labels.append(col)
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) <= 3:
            sval = set([str(x).lower() for x in unique_vals])
            if sval <= {'0', '1'} or sval <= {'yes', 'no'} or sval <= {'true', 'false'}:
                candidate_labels.append(col)

    # textual status detection
    text_status_cols = []
    for col in df.select_dtypes(include=['object', 'string']):
        sample = df[col].dropna().astype(str).str.lower().unique()[:30]
        for s in sample:
            if any(k in s for k in ['acquir', 'ipo', 'exit', 'closed', 'dead', 'operating', 'active', 'acquired', 'acquisition', 'shutdown', 'exited']):
                text_status_cols.append(col)
                break

    candidate_labels = list(dict.fromkeys(candidate_labels + text_status_cols))

    chosen_label = None
    label_note = ""

    if candidate_labels:
        # prefer exact matches
        for name in likely_names:
            for c in candidate_labels:
                if c.lower() == name:
                    chosen_label = c
                    label_note = f"Chosen because column name matched '{name}'"
                    break
            if chosen_label:
                break
        if not chosen_label:
            chosen_label = candidate_labels[0]
            label_note = "Chosen as first heuristic candidate"
    else:
        # try to find textual column with 'acquir' or 'ipo'
        for col in df.columns:
            if df[col].dtype == object:
                if df[col].astype(str).str.lower().str.contains('acquir|ipo|exit|exited|acquisition').any():
                    chosen_label = col
                    label_note = "Chosen by scanning tokens 'acquir'/'ipo' in text column"
                    break

    if chosen_label is None:
        # try any column with exactly two unique non-null values
        for col in df.columns:
            if df[col].dropna().nunique() == 2:
                chosen_label = col
                label_note = "Chosen as column with exactly 2 unique values"
                break

    if chosen_label is None:
        # give up - user must provide label
        raise ValueError("Could not detect a label column. Please provide a label column name or add a 'status' style column.")

    print("Detected label column:", chosen_label)
    print("Label note:", label_note)

    # Map common textual values to 1/0
    def map_to_binary(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if s in ['1', '1.0', 'true', 'yes', 'y', 'success', 'successful', 'operating', 'active', 'acquired', 'acquisition', 'ipo', 'exited', 'exit']:
            return 1
        if s in ['0', '0.0', 'false', 'no', 'n', 'failed', 'dead', 'closed', 'shutdown', 'inactive']:
            return 0
        # numeric-like
        try:
            v = float(s)
            if v == 1.0:
                return 1
            if v == 0.0:
                return 0
        except:
            pass
        # fallback unknown -> None (will be dropped)
        return None

    df['_mapped_label'] = df[chosen_label].map(map_to_binary)

    # If mapping produced all NaNs, try derive from status-like column
    if df['_mapped_label'].isnull().all():
        print("Mapping produced no binary labels; attempting derivation from status-like columns...")
        status_col = None
        for col in df.columns:
            if 'status' in col.lower() or 'stage' in col.lower() or 'state' in col.lower():
                status_col = col
                break
        if status_col:
            s = df[status_col].astype(str).str.lower()
            success_tokens = ['acquir', 'ipo', 'exit', 'operating', 'active', 'acquired', 'acquisition', 'exited']
            df['_mapped_label'] = s.apply(lambda x: 1 if any(t in x for t in success_tokens) else 0 if str(x).strip() != "" else np.nan)
            print("Derived label from", status_col)
        else:
            raise ValueError("Could not derive a binary label. Please create a label column or tell the script which column to use.")

    # report mapping summary
    print("Label counts (after mapping):")
    print(df['_mapped_label'].value_counts(dropna=False))

    return df, chosen_label


def run_eda_and_save(df):
    """Save some EDA artifacts (value counts, descriptive stats, missing info and simple plots)."""
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    # describe numeric
    num_desc = df.select_dtypes(include=[np.number]).describe().T
    num_desc.to_csv(os.path.join(EDA_DIR, f"numeric_describe_{now}.csv"))

    # missing values
    miss = df.isnull().sum().sort_values(ascending=False)
    miss.to_csv(os.path.join(EDA_DIR, f"missing_{now}.csv"), header=["missing_count"])

    # label distribution (if exists)
    if '_mapped_label' in df.columns:
        df['_mapped_label'].value_counts().to_csv(os.path.join(EDA_DIR, f"label_counts_{now}.csv"))

    # save small head
    df.head(200).to_csv(os.path.join(EDA_DIR, f"sample_head_{now}.csv"), index=False)

    # simple plots: missing bar and label pie
    try:
        plt.figure(figsize=(8, 4))
        miss.head(30).plot(kind='bar')
        plt.title("Top 30 columns by missing count")
        plt.tight_layout()
        plt.savefig(os.path.join(EDA_DIR, f"missing_plot_{now}.png"))
        plt.close()
    except Exception as e:
        print("Warning: could not plot missing values:", e)

    if '_mapped_label' in df.columns:
        try:
            plt.figure(figsize=(4, 4))
            df['_mapped_label'].value_counts().plot(kind='pie', autopct='%1.1f%%')
            plt.title("Label distribution")
            plt.ylabel('')
            plt.tight_layout()
            plt.savefig(os.path.join(EDA_DIR, f"label_dist_{now}.png"))
            plt.close()
        except Exception as e:
            print("Warning: could not plot label distribution:", e)

    print("EDA artifacts saved to", EDA_DIR)


def feature_engineering(df):
    """Apply light feature engineering heuristics: log funding, years since founding, drop high-card text."""
    # find funding-like columns
    funding_cols = [c for c in df.columns if any(k in c.lower() for k in ['fund', 'raised', 'amount', 'total_funding', 'funding', 'raised_amount'])]
    print("Funding-like columns found:", funding_cols)

    for c in funding_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            newc = f"log_{c}"
            df[newc] = np.log1p(df[c].clip(lower=0))
            print("Created:", newc)

    # founding date -> years since founding
    found_cols = [c for c in df.columns if any(k in c.lower() for k in ['found', 'founded', 'founding', 'start_year', 'startdate', 'founding_date'])]
    if found_cols:
        for c in found_cols:
            try:
                ser = pd.to_datetime(df[c], errors='coerce')
                if ser.notnull().any():
                    df['years_since_founding'] = datetime.now().year - ser.dt.year
                    print("Created years_since_founding from", c)
                    break
            except Exception:
                continue

    # drop high-cardinality text columns (> 200 unique) - likely names/descriptions
    drop_cols = [c for c in df.columns if df[c].dtype == object and df[c].nunique(dropna=True) > 200]
    if drop_cols:
        print(f"Dropping {len(drop_cols)} high-cardinality text columns (heuristic). Example:", drop_cols[:5])
        df.drop(columns=drop_cols, inplace=True)

    return df


def build_preprocessor_and_save(X_train, X_test):
    """
    Build preprocessing pipeline and save artifacts used by training and frontend:
    - preprocessor.pkl (joblib)
    - feature_order.json
    - num_stats.json (means & scales)
    - cat_lists.json
    Also save X_train.csv and X_test.csv (with label column)
    """
    # choose numeric and categorical features
    all_features = X_train.columns.tolist()
    numeric_feats = [c for c in all_features if pd.api.types.is_numeric_dtype(X_train[c])]
    categorical_feats = [c for c in all_features if c not in numeric_feats]

    print("Numeric features:", numeric_feats)
    print("Categorical features (count):", len(categorical_feats))

    # cap number of categorical features for UI size if needed (optional)
    # For now keep all categorical features but warn if too many
    if len(categorical_feats) > 80:
        print("Warning: more than 80 categorical features - this may bloat the one-hot encoding. Consider reducing cardinality or using embeddings.")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_feats),
        ("cat", categorical_pipeline, categorical_feats)
    ], remainder="drop", sparse_threshold=0)

    print("Fitting preprocessor on training data...")
    preprocessor.fit(X_train)

    # transform (to confirm shapes)
    X_train_proc = preprocessor.transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    print("Processed shapes: train", X_train_proc.shape, " test", X_test_proc.shape)

    # Save preprocessor (joblib)
    joblib.dump(preprocessor, ARTIFACT_PREPROCESSOR)
    print("Saved preprocessor to", ARTIFACT_PREPROCESSOR)

    # Save feature order JSON
    feature_order = {"numeric": numeric_feats, "categorical": categorical_feats}
    with open(ARTIFACT_FEATURE_ORDER, "w") as f:
        json.dump(feature_order, f)
    print("Saved feature order to", ARTIFACT_FEATURE_ORDER)

    # Save numeric stats (means & scales) for frontend normalization
    scaler = preprocessor.named_transformers_['num'].named_steps['scaler']
    means = scaler.mean_.tolist()
    scales = scaler.scale_.tolist()
    with open(ARTIFACT_NUM_STATS, "w") as f:
        json.dump({"numeric_features": numeric_feats, "means": means, "scales": scales}, f)
    print("Saved numeric stats to", ARTIFACT_NUM_STATS)

    # Save categorical lists (ordered categories for each categorical feature)
    ohe = preprocessor.named_transformers_['cat'].named_steps['ohe']
    cat_lists = [list(map(str, arr.tolist())) for arr in ohe.categories_]
    with open(ARTIFACT_CAT_LISTS, "w") as f:
        json.dump({"categorical_features": categorical_feats, "categories": cat_lists}, f)
    print("Saved categorical lists to", ARTIFACT_CAT_LISTS)

    return preprocessor, feature_order


def main(args):
    df = load_data(args.data)

    # label detection / mapping
    df, chosen_label_col = infer_or_map_label(df)

    # EDA
    run_eda_and_save(df)

    # feature engineering
    df = feature_engineering(df)

    # Prepare modeling dataset
    # drop rows with missing mapped label
    df_model = df.dropna(subset=['_mapped_label']).copy()
    print("After dropping missing label, shape:", df_model.shape)

    # Identify candidate features: drop label-like and any obvious ids
    exclude = ['_mapped_label', chosen_label_col]
    # add common id-like names
    id_like = [c for c in df_model.columns if any(k in c.lower() for k in ['id', 'name', 'uuid', 'company', 'url', 'website'])]
    exclude += id_like
    exclude = list(set(exclude))
    print("Excluding columns from features (sample):", exclude[:10])

    candidate_features = [c for c in df_model.columns if c not in exclude]
    # remove columns that are raw text with very high cardinality (already dropped earlier, but double-check)
    candidate_features = [c for c in candidate_features if not (df_model[c].dtype == object and df_model[c].nunique(dropna=True) > 200)]
    print("Candidate features count:", len(candidate_features))

    X = df_model[candidate_features].copy()
    y = df_model['_mapped_label'].astype(int).copy()

    # Coerce numeric-like columns
    for c in X.columns:
        if pd.api.types.is_object_dtype(X[c]):
            # attempt to coerce if it looks numeric
            try:
                X[c] = pd.to_numeric(X[c], errors='ignore')
            except:
                pass

    # Now split into train/test (stratified)
    if y.nunique() > 1:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=SEED, stratify=y)
    else:
        raise ValueError("Target has only one class after mapping. Cannot proceed.")

    # Save train/test CSV (for reproducibility/training ops)
    train_df = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    test_df = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    print("Saved train/test CSV to", TRAIN_CSV, TEST_CSV)

    # Build preprocessor and save artifacts
    preprocessor, feature_order = build_preprocessor_and_save(X_train, X_test)

    print("\nPreprocessing complete. Artifacts written to 'model/' directory.")
    print("Next: run src/train.py to train the TensorFlow model using /data/train_data.csv and the saved preprocessor.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess startup dataset and save artifacts for training + frontend.")
    parser.add_argument("--data", type=str, default=DATA_CSV, help="Path to startup_data.csv")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test size fraction")
    args = parser.parse_args()
    main(args)
