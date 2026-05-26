# scripts/06_train_baseline_ablation.py
# [Changes]: Added logic to filter relaxation features based on env var ABLATION_NO_ANCHORS

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
import datetime

import config

OUT_ROOT = Path(config.OUT_DIR)
FEAT_DIR = OUT_ROOT / "04_features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = os.environ.get("TARGET", "SoH_trend").strip()
KEYS = ["vin", "t_start", "t_end"]

DEFAULT_FROZEN = r"E:\RAW_DATA\outputs\04_features\dataset_all_C_frozen.parquet"
DATASET = Path(os.environ.get("DATASET", DEFAULT_FROZEN)).expanduser()

MODE = os.environ.get("MODE", "holdout").strip().lower()
SEED = int(os.environ.get("SEED", "42"))
HOLDOUT_FRAC = float(os.environ.get("HOLDOUT_FRAC", "0.2"))

# === [New] Ablation Flag ===
ABLATION_NO_ANCHORS = os.environ.get("ABLATION_NO_ANCHORS", "0") == "1"
if ABLATION_NO_ANCHORS:
    OUT_TAG = os.environ.get("OUT_TAG", "BASELINE_NO_ANCHORS").strip()
else:
    OUT_TAG = os.environ.get("OUT_TAG", "BASELINE").strip()

# gated fusion params
DIFF_CLIP = float(os.environ.get("DIFF_CLIP", "0.008"))
W_BASE = float(os.environ.get("W_BASE", "0.30"))
W_STRICT_BONUS = float(os.environ.get("W_STRICT_BONUS", "0.35"))
W_MAX = float(os.environ.get("W_MAX", "0.70"))

POST_MIN_REST_S = int(os.environ.get("POST_MIN_REST_S", "1800"))
PRE_MIN_REST_S = int(os.environ.get("PRE_MIN_REST_S", "3600"))
PRE_MAX_GAP_S = int(os.environ.get("PRE_MAX_GAP_S", "3600"))


def load_feature_list(fp: Path) -> list[str]:
    if not fp.exists():
        raise FileNotFoundError(f"Missing feature list: {fp}")
    df = pd.read_csv(fp)
    if "feature" in df.columns:
        feats = df["feature"].astype(str).tolist()
    else:
        feats = df.iloc[:, 0].astype(str).tolist()
    feats = [f for f in feats if f and f.lower() != "nan"]
    
    # === [New] Ablation Logic ===
    if ABLATION_NO_ANCHORS:
        print(">>> [ABLATION] Filtering out Relaxation Anchors...")
        original_len = len(feats)
        # Filter features containing 'relax', 'rest', etc.
        block_list = ["relax", "rest", "rst", "t_end", "t_start"] # t_end/start might leak info if used as features
        feats = [f for f in feats if not any(b in f.lower() for b in block_list)]
        print(f">>> [ABLATION] Features reduced from {original_len} to {len(feats)}")
        
    return list(dict.fromkeys(feats))


def build_gate_cols(df: pd.DataFrame) -> pd.DataFrame:
    # (保持原样不变)
    df = df.copy()
    has_post = df["post_relax_n"].notna() if "post_relax_n" in df.columns else pd.Series(False, index=df.index)
    has_pre = df["pre_relax_n"].notna() if "pre_relax_n" in df.columns else pd.Series(False, index=df.index)

    if "any_hit" in df.columns:
        has_any = pd.to_numeric(df["any_hit"], errors="coerce").fillna(0).astype("int64") > 0
    else:
        has_any = (has_post | has_pre)

    df["has_any_relax"] = has_any.astype("int8")

    post_strict = has_post.copy()
    if "rst_duration_s" in df.columns:
        post_strict &= (pd.to_numeric(df["rst_duration_s"], errors="coerce") >= POST_MIN_REST_S)

    pre_strict = has_pre.copy()
    if "pre_rest_dur_s" in df.columns:
        pre_strict &= (pd.to_numeric(df["pre_rest_dur_s"], errors="coerce") >= PRE_MIN_REST_S)
    if "pre_gap_s" in df.columns:
        pre_strict &= (pd.to_numeric(df["pre_gap_s"], errors="coerce") <= PRE_MAX_GAP_S)

    df["has_any_relax_strict"] = (post_strict | pre_strict).fillna(False).astype("int8")
    return df


def build_Xy(df: pd.DataFrame, feature_cols: list[str]):
    y = pd.to_numeric(df[TARGET], errors="coerce").astype("float64").to_numpy()
    X = df[feature_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y


def main():
    print(f"Start Training Baseline | TARGET={TARGET} MODE={MODE} OUT_TAG={OUT_TAG}")
    print(f"ABLATION_NO_ANCHORS={ABLATION_NO_ANCHORS}")
    
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    # 1. Load Data
    print("Loading dataset...")
    df = pd.read_parquet(DATASET)
    print(f"Loaded {len(df)} rows.")

    # 2. Load Features
    feat_list_path = FEAT_DIR / "features_FINAL_core.csv"  # 假设这是您的特征列表文件
    # 如果找不到，尝试自动搜索
    if not feat_list_path.exists():
        candidates = list(FEAT_DIR.glob("features_FINAL_core*.csv"))
        if candidates:
            feat_list_path = candidates[0]
            print(f"Auto-detected feature list: {feat_list_path}")
    
    FEAT_COLS = load_feature_list(feat_list_path)
    print(f"Feature count: {len(FEAT_COLS)}")
    print(f"Features: {FEAT_COLS[:5]} ...")

    # 3. Split
    vins = df["vin"].unique()
    rng = np.random.RandomState(SEED)
    rng.shuffle(vins)
    n_holdout = int(len(vins) * HOLDOUT_FRAC)
    val_vins = set(vins[:n_holdout])
    train_vins = set(vins[n_holdout:])

    print(f"Train VINs: {len(train_vins)}, Val VINs: {len(val_vins)}")

    tr_df = df[df["vin"].isin(train_vins)].copy()
    va_df = df[df["vin"].isin(val_vins)].copy()

    X_train, y_train = build_Xy(tr_df, FEAT_COLS)
    X_val, y_val = build_Xy(va_df, FEAT_COLS)

    # 4. Train
    print("Training HistGradientBoostingRegressor...")
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=31,
        random_state=SEED,
        verbose=1
    )
    model.fit(X_train, y_train)

    # 5. Eval
    p_train = model.predict(X_train)
    p_val = model.predict(X_val)

    mae_tr = mean_absolute_error(y_train, p_train)
    mae_va = mean_absolute_error(y_val, p_val)

    print(f"[RESULT] Train MAE: {mae_tr:.6f}")
    print(f"[RESULT] Val MAE:   {mae_va:.6f}")

    # 6. Save
    model_path = OUT_ROOT / f"model_{OUT_TAG}.pkl"
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")

    # Save predictions for analysis
    va_df["pred"] = p_val
    va_out = OUT_ROOT / f"preds_val_{OUT_TAG}.csv"
    va_df[["vin", "t_start", TARGET, "pred"]].to_csv(va_out, index=False)
    print(f"Val preds saved to: {va_out}")

if __name__ == "__main__":
    main()