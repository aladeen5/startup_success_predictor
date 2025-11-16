import os
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score

# Paths MUST match preprocess.py
TRAIN_CSV = os.path.join("data", "train_data.csv")
TEST_CSV = os.path.join("data", "test_data.csv")
MODEL_DIR = "model"
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
FEATURE_ORDER_PATH = os.path.join(MODEL_DIR, "feature_order.json")

BEST_MODEL_KERAS = os.path.join(MODEL_DIR, "best_model.keras")
FINAL_TFLITE = os.path.join(MODEL_DIR, "model.tflite")


def load_feature_order(path):
    """Load the numeric + categorical ordering."""
    with open(path, "r") as f:
        d = json.load(f)
    numeric = d["numeric"]
    categorical = d["categorical"]
    return numeric + categorical


def build_model(input_dim):
    """Simple, stable binary classifier."""
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return m


def main(args):
    print("===== LOADING DATA =====")
    df_train = pd.read_csv(TRAIN_CSV)
    df_test = pd.read_csv(TEST_CSV)

    # last column is _mapped_label
    y_train = df_train["_mapped_label"].astype(int)
    y_test = df_test["_mapped_label"].astype(int)

    df_train = df_train.drop(columns=["_mapped_label"])
    df_test = df_test.drop(columns=["_mapped_label"])

    print("Train shape:", df_train.shape)
    print("Test shape:", df_test.shape)

    # Load preprocessor
    print("\n===== LOADING PREPROCESSOR =====")
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Load feature order
    print("Loading feature_order.json ...")
    feature_order = load_feature_order(FEATURE_ORDER_PATH)

    missing = [c for c in feature_order if c not in df_train.columns]
    if missing:
        print("\n🔥 ERROR: train_data.csv is missing required columns:")
        for m in missing:
            print(" -", m)
        return

    df_train = df_train[feature_order]
    df_test = df_test[feature_order]

    print("Applying preprocessor...")
    X_train = preprocessor.transform(df_train)
    X_test = preprocessor.transform(df_test)

    print("Processed shapes:", X_train.shape, X_test.shape)

    print("\n===== BUILDING MODEL =====")
    model = build_model(X_train.shape[1])

    ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
        BEST_MODEL_KERAS,
        monitor="val_auc",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    print("\n===== TRAINING =====")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        callbacks=[ckpt_cb],
        verbose=2
    )

    print("\n===== BEST CHECKPOINT EVALUATION =====")
    best = tf.keras.models.load_model(BEST_MODEL_KERAS)

    preds_prob = best.predict(X_test)
    preds = (preds_prob >= 0.5).astype(int)

    print("Classification Report:")
    print(classification_report(y_test, preds))

    auc = roc_auc_score(y_test, preds_prob)
    print("ROC AUC:", auc)

    print("\n===== CONVERTING TO TFLITE =====")
    converter = tf.lite.TFLiteConverter.from_keras_model(best)
    tflite_model = converter.convert()

    with open(FINAL_TFLITE, "wb") as f:
        f.write(tflite_model)

    print(f"TFLite model saved to {FINAL_TFLITE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    main(args)

