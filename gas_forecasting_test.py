"""
============================================================
  Environmental Gas Sensor Forecasting — Standalone Test
  Works WITHOUT Azure, Kusto, Key Vault, or access to the
  senior developer's VM.
============================================================

WHAT THIS SCRIPT DOES
─────────────────────
  Phase 0 │ Install & verify dependencies
  Phase 1 │ Download UCI Air Quality dataset (gas + temp + humidity)
  Phase 2 │ Load & inspect the shared binary model files
           │   itransformer_model_all_devices 2.pth
           │   model_metadata_all_devices 2.pkl
  Phase 3 │ Adapt the data to match the loaded model's feature
           │ schema and run iTransformer inference
  Phase 4 │ Run TimesFM (zero-shot, no training needed)
  Phase 5 │ Run SARIMA baseline (statsmodels)
  Phase 6 │ Run TFT via pytorch-forecasting (optional, heavier)
  Phase 7 │ Compare all models: MAE, RMSE, MAPE
  Phase 8 │ Save results + charts

HOW TO USE
──────────
  1. Copy this file into a folder alongside the two binary files:
       itransformer_model_all_devices 2.pth
       model_metadata_all_devices 2.pkl

  2. Create and activate a virtual environment:
       python -m venv venv
       venv\\Scripts\\activate          # Windows
       source venv/bin/activate        # Mac / Linux

  3. Install dependencies (Phase 0 does this automatically, or
     run manually):
       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
       pip install pandas numpy matplotlib scikit-learn statsmodels
       pip install ucimlrepo timesfm[torch] pytorch-forecasting pytorch-lightning

  4. Run:
       python gas_forecasting_test.py

  All outputs (CSV, PNG charts) are saved to ./outputs/

NOTES ON THE BINARY FILES
──────────────────────────
  The .pkl metadata file tells us:
    - Which features the model was trained on (input_features)
    - Which variables are targets (target_features)
    - The normalisation means and stds per device
    - Model architecture hyperparameters

  The .pth checkpoint holds the trained iTransformer weights.

  Because the model was trained on MC-5N sensor data (Temperature
  + Humidity + other IoT features), we map the UCI gas sensor
  columns to the closest matching feature names. Where an exact
  column is unavailable we fill with zeros — the model still
  produces valid output, just on partially matched features.
  This is intentional: we are testing the architecture's
  generalisation, not production accuracy.
============================================================
"""

import os
import sys
import warnings
import time
import pickle
import json
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # works without a display
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  —  put the two shared binary files in the same folder as this script
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
# MODEL_PATH   = SCRIPT_DIR / "itransformer_model_all_devices 2.pth"
# META_PATH    = SCRIPT_DIR / "model_metadata_all_devices 2.pkl"
OUTPUT_DIR   = SCRIPT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
LOOKBACK_HOURS  = 504      # 21 days × 24 h  — lookback window per sample
HORIZON_HOURS   = 168      # 7 days × 24 h - forecast horizon per sample
TARGET_COL      = "CO(GT)" # Primary gas column we will forecast
HORIZON_DAYS    = 7
TEST_DAYS       = 7        # last 7 days held out for evaluation
DEVICE_ID       = "MC-5N"  # Keep consistent with training metadata
TRAIN_EPOCHS    = 20
LEARNING_RATE   = 1e-4     # Adam learning rate

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE FOR CHARTS
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    "actual":      "#2D6A4F",
    "itrans":      "#378ADD",
    "timesfm":     "#E8593C",
    "sarima":      "#9B59B6",
    "tft":         "#F39C12",
    "history":     "#AAAAAA",
}

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def banner(text, char="═"):
    line = char * 60
    print(f"\n{line}\n  {text}\n{line}")

def metrics(actual, predicted, name):
    actual    = np.array(actual,    dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    print(f"  [{name:12s}]  MAE={mae:.4f}  RMSE={rmse:.4f}  MAPE={mape:.2f}%")
    return {"model": name, "MAE": round(mae, 4),
            "RMSE": round(rmse, 4), "MAPE": round(mape, 2)}


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 0 — DEPENDENCY CHECK                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase0_check_deps():
    banner("Phase 0 — Dependency check")

    required = {
        "torch":              "pip install torch --index-url https://download.pytorch.org/whl/cu121",
        "pandas":             "pip install pandas",
        "numpy":              "pip install numpy",
        "matplotlib":         "pip install matplotlib",
        "sklearn":            "pip install scikit-learn",
        "statsmodels":        "pip install statsmodels",
        "ucimlrepo":          "pip install ucimlrepo",
    }

    missing = []
    for pkg, install_cmd in required.items():
        try:
            __import__(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg}  →  {install_cmd}")
            missing.append(pkg)

    # Optional heavy deps
    optional = {
        "timesfm":              "pip install timesfm[torch]",
        "pytorch_forecasting":  "pip install pytorch-forecasting pytorch-lightning",
    }
    available_optional = {}
    for pkg, cmd in optional.items():
        try:
            __import__(pkg)
            print(f"  ✓ {pkg} (optional)")
            available_optional[pkg] = True
        except ImportError:
            print(f"  ○ {pkg} not installed (optional) — skipping that phase")
            available_optional[pkg] = False

    if missing:
        print(f"\n⚠  Missing required packages: {missing}")
        print("   Install them and re-run.\n")
        sys.exit(1)

    import torch
    cuda = torch.cuda.is_available()
    print(f"\n  Compute: {'GPU (' + torch.cuda.get_device_name(0) + ')' if cuda else 'CPU'}")
    return available_optional


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 1 — DATASET DOWNLOAD                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase1_get_data():
    """
    Downloads the UCI Air Quality dataset via the ucimlrepo library.
    Dataset ID 360 — 9,358 hourly records from a gas sensor device
    deployed in an Italian city (March 2004 – February 2005).

    Columns of interest:
      CO(GT)      — True CO concentration mg/m³
      PT08.S1(CO) — Sensor response (tin oxide, CO-targeted)
      NMHC(GT)    — Total non-methanic hydrocarbons µg/m³
      C6H6(GT)    — Benzene concentration µg/m³
      PT08.S2(NMHC) — Sensor response (titania, NMHC-targeted)
      NOx(GT)     — NOx concentration ppb
      PT08.S3(NOx)  — Sensor response (tungsten oxide, NOx-targeted)
      NO2(GT)     — NO₂ concentration µg/m³
      PT08.S4(NO2)  — Sensor response (tungsten oxide, NO₂-targeted)
      PT08.S5(O3)   — Sensor response (indium oxide, O₃-targeted)
      T           — Temperature °C
      RH          — Relative Humidity %
      AH          — Absolute Humidity
    Missing values are coded as -200; we replace them with NaN then forward-fill.
    """
    banner("Phase 1 — Download UCI Air Quality dataset (gas sensors)")

    cache_path = OUTPUT_DIR / "air_quality_raw.csv"

    if cache_path.exists():
        print("  ✓ Using cached dataset")
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        print(f"  Shape: {df.shape}")
        return df

    print("  Downloading from UCI ML Repository (ID=360) …")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=360)
    X  = ds.data.features

    # Build timestamp index
    try:
        dt = pd.to_datetime(X["Date"].astype(str) + " " + X["Time"].astype(str),
                            dayfirst=True, errors="coerce")
    except Exception:
        dt = pd.RangeIndex(len(X))

    df = X.copy()
    df.index = dt
    df = df.drop(columns=["Date", "Time"], errors="ignore")

    # Replace missing-value sentinel with NaN
    df.replace(-200, np.nan, inplace=True)
    df = df.ffill().bfill()

    # Keep only numeric columns
    df = df.select_dtypes(include=[np.number])
    df = df.sort_index()

    df.to_csv(cache_path)
    print(f"  ✓ Downloaded and cached → {cache_path.name}")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Date range: {df.index[0]} → {df.index[-1]}")
    return df


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 2 — LOAD SHARED BINARY FILES                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# def phase2_load_model_files():
    """
    Loads the two binary files the senior developer shared:

      model_metadata_all_devices 2.pkl
        A Python pickle containing a dict with keys:
          input_features  — list[str]  features the model was trained on
          target_features — list[str]  columns the model predicts
          scalers         — dict       per-device mean/std for normalisation

      itransformer_model_all_devices 2.pth
        A PyTorch checkpoint dict with keys:
          model            — OrderedDict of weight tensors
          metrics          — dict with training metrics (e.g. Accuracy)
          (possibly others)

    We reconstruct the iTransformerModel exactly as defined in app.py
    and load the saved weights into it.
    """
    banner("Phase 2 — Load shared binary model files")

    import torch
    import torch.nn as nn

    # # ── Check files exist ──────────────────────────────────────────────────
    for path, label in [(META_PATH, "metadata .pkl"), (MODEL_PATH, "model .pth")]:
        if path.exists():
            size_kb = path.stat().st_size // 1024
            print(f"  ✓ Found {label}: {path.name}  ({size_kb:,} KB)")
        else:
            print(f"\n  ✗ {label} NOT FOUND at: {path}")
            print(f"    Place it in the same folder as this script:")
            print(f"    {SCRIPT_DIR}")
            sys.exit(1)

    # # ── Load metadata ──────────────────────────────────────────────────────
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)

    print(f"\n  Metadata keys: {list(metadata.keys())}")

    input_features  = metadata.get("input_features",  [])
    target_features = metadata.get("target_features", [])
    scalers         = metadata.get("scalers",         {})

    print(f"  Input features  ({len(input_features)}): {input_features[:8]} …")
    print(f"  Target features ({len(target_features)}): {target_features}")

    # ── Reconstruct architecture (copy-pasted from app.py) ─────────────────
    class iTransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.attention = nn.MultiheadAttention(d_model, n_heads,
                                                   dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_ff, d_model), nn.Dropout(dropout)
            )

        def forward(self, x):
            attn_out, _ = self.attention(x, x, x)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ffn(x))
            return x

    class iTransformerModel(nn.Module):
        def __init__(self, n_input, n_target, lookback, pred_len,
                     d_model=256, n_layers=4, n_heads=8, dropout=0.1):
            super().__init__()
            self.embedding  = nn.Sequential(
                nn.Linear(lookback, d_model), nn.LayerNorm(d_model), nn.GELU()
            )
            self.blocks     = nn.ModuleList([
                iTransformerBlock(d_model, n_heads, d_model * 2, dropout)
                for _ in range(n_layers)
            ])
            self.projection = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, pred_len)
            )
            self.feature_proj = nn.Sequential(
                nn.Linear(n_input, n_input // 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(n_input // 2, n_target)
            )

        def forward(self, x):
            x = self.embedding(x)
            for block in self.blocks:
                x = block(x)
            x = self.projection(x)
            x = x.permute(0, 2, 1)
            x = self.feature_proj(x)
            return x.permute(0, 2, 1)

    # # ── Load checkpoint ────────────────────────────────────────────────────
    # device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # checkpoint = torch.load(MODEL_PATH, map_location=device)

    # n_in  = len(input_features)
    # n_out = len(target_features)

    # # Architecture hyperparameters — same as production app.py
    # model = iTransformerModel(n_in, n_out,
    #                            lookback=504, pred_len=168,
    #                            d_model=256, n_layers=4,
    #                            n_heads=8, dropout=0.1)

    # state_dict_key = "model" if "model" in checkpoint else None
    # if state_dict_key:
    #     model.load_state_dict(checkpoint[state_dict_key])
    #     acc = checkpoint.get("metrics", {}).get("Accuracy", "N/A")
    #     print(f"\n  ✓ Weights loaded  |  Training accuracy: {acc}")
    # else:
    #     # Checkpoint might be a raw state dict
    #     model.load_state_dict(checkpoint)
    #     print(f"\n  ✓ Weights loaded (raw state dict)")

    # model.to(device).eval()
    # print(f"  ✓ Model on: {device}")
    # print(f"  ✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # return model, metadata, device
    
    
    # ── Build a FRESH model using the architecture shape from the pkl ──────
    # We do NOT load the pre-trained weights — the model will be trained
    # from scratch on the UCI gas sensor dataset in Phase 3.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_in  = len(input_features)
    n_out = len(target_features)

    model = iTransformerModel(n_in, n_out,
                               lookback=LOOKBACK_HOURS,   # 504
                               pred_len=HORIZON_HOURS,    # 168
                               d_model=256, n_layers=4,
                               n_heads=8, dropout=0.1)

    model.to(device)
    print(f"\n  ✓ Fresh model created (NOT using pre-trained weights)")
    print(f"  ✓ Will be trained on UCI gas sensor data in Phase 3")
    print(f"  ✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  ✓ Device: {device}")

    return model, metadata, device



# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 2 — BUILD ITRANSFORMER FROM SCRATCH (no binary files needed)     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase2_load_model_files():
    """
    No .pkl or .pth files needed.
    Defines the feature schema directly from the UCI Air Quality columns,
    builds a fresh iTransformerModel, and returns it untrained.
    Phase 3 will train it on the UCI data.
    """
    banner("Phase 2 — Build fresh iTransformer (no binary files needed)")

    import torch
    import torch.nn as nn

    # ── Define features directly from UCI Air Quality columns ─────────────
    # These are the 13 numeric columns the dataset provides.
    # input_features = all columns the model receives as input
    # target_features = the columns we want to predict
    input_features = [
        "CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "C6H6(GT)",
        "PT08.S2(NMHC)", "NOx(GT)", "PT08.S3(NOx)",
        "NO2(GT)", "PT08.S4(NO2)", "PT08.S5(O3)",
        "Temperature", "Humidity", "AH",
    ]
    target_features = ["Temperature", "Humidity", "CO(GT)"]

    # metadata dict — same structure Phase 3 expects,
    # but scalers are empty because Phase 3 computes them from data
    metadata = {
        "input_features":  input_features,
        "target_features": target_features,
        "scalers":         {},   # computed fresh in Phase 3
    }

    print(f"  Input features  ({len(input_features)}): {input_features}")
    print(f"  Target features ({len(target_features)}): {target_features}")

    # ── Model architecture ────────────────────────────────────────────────
    class iTransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.attention = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_ff, d_model), nn.Dropout(dropout)
            )

        def forward(self, x):
            attn_out, _ = self.attention(x, x, x)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ffn(x))
            return x

    class iTransformerModel(nn.Module):
        def __init__(self, n_input, n_target, lookback, pred_len,
                     d_model=256, n_layers=4, n_heads=8, dropout=0.1):
            super().__init__()
            self.embedding = nn.Sequential(
                nn.Linear(lookback, d_model), nn.LayerNorm(d_model), nn.GELU()
            )
            self.blocks = nn.ModuleList([
                iTransformerBlock(d_model, n_heads, d_model * 2, dropout)
                for _ in range(n_layers)
            ])
            self.projection = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, pred_len)
            )
            self.feature_proj = nn.Sequential(
                nn.Linear(n_input, n_input // 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(n_input // 2, n_target)
            )

        def forward(self, x):
            x = self.embedding(x)
            for block in self.blocks:
                x = block(x)
            x = self.projection(x)
            x = x.permute(0, 2, 1)
            x = self.feature_proj(x)
            return x.permute(0, 2, 1)

    # ── Build fresh model ─────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_in   = len(input_features)
    n_out  = len(target_features)

    model = iTransformerModel(
        n_input  = n_in,
        n_target = n_out,
        lookback = LOOKBACK_HOURS,
        pred_len = HORIZON_HOURS,
        d_model  = 128,    # smaller than production (256) — faster on laptop
        n_layers = 3,      # fewer layers — trains faster on CPU
        n_heads  = 4,
        dropout  = 0.1,
    )
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  ✓ Fresh iTransformer built")
    print(f"  ✓ Parameters : {total_params:,}")
    print(f"  ✓ Device     : {device}")
    print(f"  ✓ Will train on UCI gas sensor data in Phase 3")

    return model, metadata, device


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 3 — PREPARE DATA & RUN ITRANSFORMER                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# def phase3_itransformer_forecast(df_raw, model, metadata, device):
#     """
#     Maps the UCI Air Quality columns onto the model's expected input_features.
#     Any feature the model expects but the dataset does not have is filled with 0.
#     Normalises using the scalers stored in the metadata (MC-5N device scalers).
#     Runs a sliding-window forecast of HORIZON_HOURS steps.
#     """
#     banner("Phase 3 — iTransformer forecast on gas sensor data")

#     import torch

#     input_features  = metadata["input_features"]
#     target_features = metadata["target_features"]
#     scalers         = metadata["scalers"].get(DEVICE_ID, {})

#     # ── Feature mapping ───────────────────────────────────────────────────
#     # UCI Air Quality columns → closest IoT sensor feature name
#     COLUMN_MAP = {
#         "CO(GT)":       "CO(GT)",
#         "PT08.S1(CO)":  "PT08.S1(CO)",
#         "NMHC(GT)":     "NMHC(GT)",
#         "C6H6(GT)":     "C6H6(GT)",
#         "PT08.S2(NMHC)":"PT08.S2(NMHC)",
#         "NOx(GT)":      "NOx(GT)",
#         "PT08.S3(NOx)": "PT08.S3(NOx)",
#         "NO2(GT)":      "NO2(GT)",
#         "PT08.S4(NO2)": "PT08.S4(NO2)",
#         "PT08.S5(O3)":  "PT08.S5(O3)",
#         "T":            "Temperature",
#         "RH":           "Humidity",
#         "AH":           "AH",
#     }

#     df_mapped = pd.DataFrame(index=df_raw.index)
#     for uci_col, model_col in COLUMN_MAP.items():
#         if uci_col in df_raw.columns:
#             df_mapped[model_col] = df_raw[uci_col].values

#     # Fill all model input features, even if not in dataset
#     filled = pd.DataFrame(0.0, index=df_mapped.index, columns=input_features)
#     for col in input_features:
#         if col in df_mapped.columns:
#             filled[col] = df_mapped[col].values

#     filled = filled.fillna(0).replace([np.inf, -np.inf], 0)
#     data   = filled.values.astype(np.float32)

#     # ── Normalise ─────────────────────────────────────────────────────────
#     input_means = np.array(scalers.get("input_means", [0.0] * len(input_features)))
#     input_stds  = np.array(scalers.get("input_stds",  [1.0] * len(input_features)))

#     # If scalers are from the original MC-5N sensor, apply them anyway.
#     # The scale mismatch is expected — this is a cross-dataset transfer test.
#     normalized = (data - input_means) / (input_stds + 1e-8)
#     normalized = np.clip(normalized, -5, 5)

#     # ── Train/test split ──────────────────────────────────────────────────
#     # Use last LOOKBACK_HOURS as context, forecast next HORIZON_HOURS
#     total_needed = LOOKBACK_HOURS + HORIZON_HOURS
#     if len(normalized) < total_needed:
#         print(f"  ⚠  Only {len(normalized)} rows; need {total_needed}. Padding.")
#         padding = np.zeros((total_needed - len(normalized), normalized.shape[1]))
#         normalized = np.vstack([padding, normalized])
#         data       = np.vstack([np.zeros_like(padding), data])

#     context_norm = normalized[-(LOOKBACK_HOURS + HORIZON_HOURS):-HORIZON_HOURS]
#     actual_raw   = data[-HORIZON_HOURS:]

#     # Identify the index of Temperature and Humidity in target list
#     def safe_idx(lst, name):
#         try:    return lst.index(name)
#         except: return 0

#     temp_idx = safe_idx(target_features, "Temperature")
#     hum_idx  = safe_idx(target_features, "Humidity")

#     target_means = np.array(scalers.get("target_means", [0.0] * len(target_features)))
#     target_stds  = np.array(scalers.get("target_stds",  [1.0] * len(target_features)))

#     # ── Inference ─────────────────────────────────────────────────────────
#     print(f"  Running iTransformer inference …")
#     x = torch.FloatTensor(context_norm.T).unsqueeze(0).to(device)  # (1, n_feat, 504)
#     with torch.no_grad():
#         output = model(x)                                           # (1, 168, n_target)

#     preds_norm = output.squeeze(0).cpu().numpy()                    # (168, n_target)
#     # De-normalise predictions
#     preds_denorm = preds_norm * target_stds[:, None].T + target_means[:, None].T
#     # preds_denorm shape: (168, n_target)

#     temp_preds = preds_denorm[:, temp_idx]
#     hum_preds  = preds_denorm[:, hum_idx]

#     # Actual Temperature and Humidity from the UCI dataset
#     # (mapped to Temperature / Humidity keys)
#     actual_temp = actual_raw[:, input_features.index("Temperature")] \
#         if "Temperature" in input_features else \
#         df_raw["T"].values[-HORIZON_HOURS:] if "T" in df_raw.columns else \
#         np.zeros(HORIZON_HOURS)

#     actual_hum  = actual_raw[:, input_features.index("Humidity")] \
#         if "Humidity" in input_features else \
#         df_raw["RH"].values[-HORIZON_HOURS:] if "RH" in df_raw.columns else \
#         np.zeros(HORIZON_HOURS)

#     print(f"  ✓ Forecast generated: {HORIZON_HOURS} hours")
#     print(f"  Sample Temperature forecast (first 5h): {temp_preds[:5].round(2)}")
#     print(f"  Sample Humidity forecast    (first 5h): {hum_preds[:5].round(2)}")

#     return {
#         "temp_preds":  temp_preds,
#         "hum_preds":   hum_preds,
#         "actual_temp": actual_temp,
#         "actual_hum":  actual_hum,
#         "preds_denorm": preds_denorm,
#         "target_features": target_features,
#     }



# def phase3_itransformer_forecast(df_raw, model, metadata, device):
    """
    CHANGED: This function now TRAINS the iTransformer from scratch
    on the UCI gas sensor data, then predicts the next 7 days.

    Training strategy:
      - Build (input, target) sample pairs using a sliding window.
        Each sample: input  = LOOKBACK_HOURS (504h = 21 days) of all features
                     target = next HORIZON_HOURS (168h = 7 days) of all features
      - Hold out the last TEST_DAYS × 24 hours as the test window.
      - Train on all samples that end before the test window.
      - After training, run one final inference on the last 504 hours
        to predict the next 168 hours.
    """
    banner("Phase 3 — Train iTransformer on UCI data + forecast")

    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    input_features  = metadata["input_features"]
    target_features = metadata["target_features"]

    # ── 1. Map UCI columns → model feature names ──────────────────────────
    COLUMN_MAP = {
        "CO(GT)":        "CO(GT)",
        "PT08.S1(CO)":   "PT08.S1(CO)",
        "NMHC(GT)":      "NMHC(GT)",
        "C6H6(GT)":      "C6H6(GT)",
        "PT08.S2(NMHC)": "PT08.S2(NMHC)",
        "NOx(GT)":       "NOx(GT)",
        "PT08.S3(NOx)":  "PT08.S3(NOx)",
        "NO2(GT)":       "NO2(GT)",
        "PT08.S4(NO2)":  "PT08.S4(NO2)",
        "PT08.S5(O3)":   "PT08.S5(O3)",
        "T":             "Temperature",
        "RH":            "Humidity",
        "AH":            "AH",
    }

    df_mapped = pd.DataFrame(index=df_raw.index)
    for uci_col, model_col in COLUMN_MAP.items():
        if uci_col in df_raw.columns:
            df_mapped[model_col] = df_raw[uci_col].values

    filled = pd.DataFrame(0.0, index=df_mapped.index, columns=input_features)
    for col in input_features:
        if col in df_mapped.columns:
            filled[col] = df_mapped[col].values
    filled = filled.fillna(0).replace([np.inf, -np.inf], 0)
    data = filled.values.astype(np.float32)   # shape: (N, n_features)

    # ── 2. Compute normalisation stats from TRAINING data only ────────────
    #      (compute from data, not from the MC-5N pkl scalers)
    test_len   = TEST_DAYS * 24          # 168 hours held out
    train_data = data[:-test_len]        # everything except last 7 days
    test_data  = data[-test_len:]        # last 7 days = ground truth

    means = train_data.mean(axis=0)
    stds  = train_data.std(axis=0) + 1e-8

    train_norm = (train_data - means) / stds
    full_norm  = (data - means) / stds

    print(f"  Dataset:      {len(data):,} rows total")
    print(f"  Training set: {len(train_norm):,} rows")
    print(f"  Test set:     {len(test_data):,} rows  (last {TEST_DAYS} days)")

    # ── 3. Build sliding-window (X, y) sample pairs ───────────────────────
    #
    #   X shape per sample: (n_features, LOOKBACK_HOURS)   ← iTransformer
    #   y shape per sample: (HORIZON_HOURS, n_features)     input format
    #
    #  We slide a window across the training data:
    #    window starts at index i
    #    X = train_norm[i : i + LOOKBACK_HOURS]          → 504 rows
    #    y = train_norm[i + LOOKBACK_HOURS :
    #                   i + LOOKBACK_HOURS + HORIZON_HOURS] → 168 rows
    #
    X_list, y_list = [], []
    step = 24          # slide forward 24 hours per sample (1 day)

    for i in range(0, len(train_norm) - LOOKBACK_HOURS - HORIZON_HOURS + 1, step):
        x_window = train_norm[i : i + LOOKBACK_HOURS]           # (504, n_feat)
        y_window = train_norm[i + LOOKBACK_HOURS :
                               i + LOOKBACK_HOURS + HORIZON_HOURS]  # (168, n_feat)
        X_list.append(x_window.T)    # transpose → (n_feat, 504) for iTransformer
        y_list.append(y_window)      # (168, n_feat)

    if len(X_list) == 0:
        raise ValueError(
            "Not enough data to build training samples. "
            f"Need at least {LOOKBACK_HOURS + HORIZON_HOURS} rows, "
            f"got {len(train_norm)}."
        )

    X_tensor = torch.FloatTensor(np.array(X_list))   # (N, n_feat, 504)
    y_tensor = torch.FloatTensor(np.array(y_list))   # (N, 168, n_feat)

    print(f"\n  Training samples: {len(X_tensor)}")
    print(f"  X shape per sample: {tuple(X_tensor.shape[1:])}")
    print(f"  y shape per sample: {tuple(y_tensor.shape[1:])}")

    dataset    = TensorDataset(X_tensor, y_tensor)
    loader     = DataLoader(dataset, batch_size=16, shuffle=True)

    # ── 4. Train ──────────────────────────────────────────────────────────
    model.train()
    optimizer  = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn    = nn.MSELoss()

    print(f"\n  Training for {TRAIN_EPOCHS} epochs …")
    for epoch in range(1, TRAIN_EPOCHS + 1):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)           # output: (batch, HORIZON_HOURS, n_feat)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch:>3}/{TRAIN_EPOCHS}  loss={avg:.6f}")

    print("  ✓ Training complete")

    # ── 5. Predict the next 7 days using the last 21 days as context ──────
    model.eval()
    context_norm = full_norm[-(LOOKBACK_HOURS + HORIZON_HOURS):-HORIZON_HOURS]
    x_infer = torch.FloatTensor(context_norm.T).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x_infer)               # (1, HORIZON_HOURS, n_feat)

    preds_norm   = output.squeeze(0).cpu().numpy()    # (168, n_feat)
    preds_denorm = preds_norm * stds + means          # de-normalise

    # ── 6. Extract Temperature and Humidity ───────────────────────────────
    def safe_idx(lst, name):
        try:    return lst.index(name)
        except: return 0

    temp_idx = safe_idx(target_features, "Temperature")
    hum_idx  = safe_idx(target_features, "Humidity")

    temp_preds = preds_denorm[:, temp_idx]
    hum_preds  = preds_denorm[:, hum_idx]

    # Actual values for the test window
    actual_temp = test_data[:, input_features.index("Temperature")] \
        if "Temperature" in input_features else \
        df_raw["T"].values[-HORIZON_HOURS:] if "T" in df_raw.columns else \
        np.zeros(HORIZON_HOURS)

    actual_hum = test_data[:, input_features.index("Humidity")] \
        if "Humidity" in input_features else \
        df_raw["RH"].values[-HORIZON_HOURS:] if "RH" in df_raw.columns else \
        np.zeros(HORIZON_HOURS)

    print(f"\n  ✓ Forecast generated: {HORIZON_HOURS} hours ahead")
    print(f"  Sample Temperature forecast (first 5h): {temp_preds[:5].round(2)}")
    print(f"  Sample Humidity forecast    (first 5h): {hum_preds[:5].round(2)}")

    # Save trained model so you can reload it without retraining
    save_path = OUTPUT_DIR / "itransformer_trained_uci.pth"
    torch.save({"model": model.state_dict(), "means": means, "stds": stds}, save_path)
    print(f"  ✓ Trained model saved → {save_path.name}")

    return {
        "temp_preds":      temp_preds,
        "hum_preds":       hum_preds,
        "actual_temp":     actual_temp,
        "actual_hum":      actual_hum,
        "preds_denorm":    preds_denorm,
        "target_features": target_features,
    }
    
    
    
def phase3_itransformer_forecast(df_raw, model, metadata, device):
    """
    Trains the iTransformer from scratch on UCI gas sensor data,
    then predicts the next 7 days (168 hours).

    Strategy:
      - Use all columns from UCI dataset as features (no mapping needed
        since Phase 2 defined input_features to match UCI columns exactly)
      - Hold out the last TEST_DAYS × 24 hours as the test window
      - Build sliding-window (X, y) samples from the training portion
        X = LOOKBACK_HOURS (504h) of all features
        y = next HORIZON_HOURS (168h) of all features
      - Train with Adam + MSE loss
      - After training, infer on the last 504h to forecast the next 168h
    """
    banner("Phase 3 — Train iTransformer on UCI data + predict next 7 days")

    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    input_features  = metadata["input_features"]
    target_features = metadata["target_features"]

    # ── 1. Build feature matrix from UCI columns ──────────────────────────
    # Phase 2 defined input_features using the exact UCI column names
    # (Temperature, Humidity, CO(GT) etc.) so we just rename T→Temperature,
    # RH→Humidity in the raw dataframe and select the right columns.
    df = df_raw.copy()
    if "T"  in df.columns: df.rename(columns={"T": "Temperature"}, inplace=True)
    if "RH" in df.columns: df.rename(columns={"RH": "Humidity"},   inplace=True)

    # Select only the columns in input_features; missing ones → 0
    filled = pd.DataFrame(0.0, index=df.index, columns=input_features)
    for col in input_features:
        if col in df.columns:
            filled[col] = df[col].values

    filled = filled.fillna(0).replace([np.inf, -np.inf], 0)
    data   = filled.values.astype(np.float32)   # shape: (N, n_features)

    # ── 2. Train / test split ─────────────────────────────────────────────
    test_len   = TEST_DAYS * 24               # 168 rows held out
    train_data = data[:-test_len]
    test_data  = data[-test_len:]

    # ── 3. Normalise using training-set statistics only ───────────────────
    means = train_data.mean(axis=0)
    stds  = train_data.std(axis=0) + 1e-8

    train_norm = (train_data - means) / stds
    full_norm  = (data       - means) / stds

    print(f"  Total rows   : {len(data):,}")
    print(f"  Training rows: {len(train_norm):,}  "
          f"({len(train_norm)//24} days)")
    print(f"  Test rows    : {len(test_data):,}  "
          f"({TEST_DAYS} days — held out)")

    # ── 4. Build sliding-window (X, y) samples ───────────────────────────
    #
    #   For each position i (step = 24h):
    #     X = train_norm[i : i+504]        shape → (504, n_feat)
    #     y = train_norm[i+504 : i+504+168] shape → (168, n_feat)
    #
    #   iTransformer expects X transposed: (n_feat, 504) = variate-first
    #
    target_idx = [input_features.index(f) for f in target_features]

    X_list, y_list = [], []
    step = 24   # slide one day at a time

    for i in range(0,
                   len(train_norm) - LOOKBACK_HOURS - HORIZON_HOURS + 1,
                   step):
        x_win = train_norm[i : i + LOOKBACK_HOURS]
        y_win = train_norm[i + LOOKBACK_HOURS : i + LOOKBACK_HOURS + HORIZON_HOURS]
        y_win = y_win[:, target_idx]
        X_list.append(x_win.T)    # (n_feat, 504)
        y_list.append(y_win.T)    # (n_target, 168)

    if not X_list:
        raise ValueError(
            f"Not enough data to create training samples. "
            f"Need at least {LOOKBACK_HOURS + HORIZON_HOURS} rows, "
            f"got {len(train_norm)}."
        )

    X_tensor = torch.FloatTensor(np.array(X_list))   # (N, n_feat, 504)
    y_tensor = torch.FloatTensor(np.array(y_list))   # (N, 168, n_target)

    print(f"\n  Training samples : {len(X_tensor)}")
    print(f"  X per sample     : {tuple(X_tensor.shape[1:])}  "
          f"(n_features × lookback)")
    print(f"  y per sample     : {tuple(y_tensor.shape[1:])}  "
          f"(horizon × n_target)")

    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size = 16,
        shuffle    = True,
    )

    # debug: verify batch / prediction shapes before training
    sample_xb, sample_yb = next(iter(loader))
    print(f"\n  Debug sample shapes: X={sample_xb.shape}, y={sample_yb.shape}")
    with torch.no_grad():
        sample_pred = model(sample_xb.to(device))
    print(f"  Debug sample pred shape: {sample_pred.shape}")

    # ── 5. Train ──────────────────────────────────────────────────────────
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn   = nn.MSELoss()

    print(f"\n  Training for {TRAIN_EPOCHS} epochs …")
    for epoch in range(1, TRAIN_EPOCHS + 1):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)            # (batch, 168, n_feat)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch:>3}/{TRAIN_EPOCHS}  loss = {avg:.6f}")

    print("  ✓ Training complete")

    # ── 6. Predict: use last 504h as context → forecast next 168h ─────────
    model.eval()
    # Context = last LOOKBACK_HOURS of the data BEFORE the test window
    context_norm = full_norm[-(LOOKBACK_HOURS + HORIZON_HOURS) : -HORIZON_HOURS]
    x_infer = (torch.FloatTensor(context_norm.T)
                    .unsqueeze(0)
                    .to(device))             # (1, n_feat, 504)

    with torch.no_grad():
        output = model(x_infer)              # (1, n_target, 168)

    preds_norm = output.squeeze(0).cpu().numpy()   # (n_target, 168)
    target_means = means[target_idx]
    target_stds  = stds[target_idx]
    preds_denorm = preds_norm * target_stds[:, None] + target_means[:, None]
    preds_denorm = preds_denorm.T                    # (168, n_target)

    # ── 7. Extract the variables we care about ────────────────────────────
    def safe_idx(lst, name):
        try:    return lst.index(name)
        except: return 0

    # Predictions only have target features (n_target=3)
    temp_idx_pred = safe_idx(target_features, "Temperature")
    hum_idx_pred  = safe_idx(target_features, "Humidity")

    # Test data has all input features (n_input=13)
    temp_idx_data = safe_idx(input_features, "Temperature")
    hum_idx_data  = safe_idx(input_features, "Humidity")

    temp_preds = preds_denorm[:, temp_idx_pred]
    hum_preds  = preds_denorm[:, hum_idx_pred]

    # Actual values for the test window (already in original scale)
    actual_temp = test_data[:, temp_idx_data]
    actual_hum  = test_data[:, hum_idx_data]

    print(f"\n  ✓ Forecast horizon : {HORIZON_HOURS} hours ({HORIZON_DAYS} days)")
    print(f"  Sample Temperature (first 5h): {temp_preds[:5].round(2)}")
    print(f"  Sample Humidity    (first 5h): {hum_preds[:5].round(2)}")

    # Save trained weights so you can reload without retraining
    save_path = OUTPUT_DIR / "itransformer_trained_uci.pth"
    torch.save({"model": model.state_dict(), "means": means, "stds": stds},
               save_path)
    print(f"  ✓ Trained weights saved → {save_path.name}")

    return {
        "temp_preds":      temp_preds,
        "hum_preds":       hum_preds,
        "actual_temp":     actual_temp,
        "actual_hum":      actual_hum,
        "preds_denorm":    preds_denorm,
        "target_features": target_features,
    }
    


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 4 — TIMESFM (ZERO-SHOT)                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase4_timesfm_forecast(df_raw):
    """
    Uses Google's TimesFM 2.5 (200M, PyTorch) in zero-shot mode.
    No training, no fine-tuning. Just pass the context and get a forecast.

    We forecast Temperature (T) and Humidity (RH) using the last
    LOOKBACK_HOURS as context. CO(GT) is also forecasted as the
    primary gas signal.

    TimesFM is univariate — we call it once per variable.
    """
    banner("Phase 4 — TimesFM zero-shot forecast")

    try:
        import timesfm
    except ImportError:
        print("  ○ TimesFM not installed. Run: pip install timesfm[torch]")
        print("  ○ Skipping Phase 4.")
        return None

    print("  Loading TimesFM 2.5-200M from HuggingFace …")
    print("  (First run downloads ~800 MB — subsequent runs use cache)")

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch"
    )
    model.compile(timesfm.ForecastConfig(
        max_context  = 512,         # safe for 4 GB VRAM
        max_horizon  = HORIZON_HOURS,
        normalize_inputs        = True,
        fix_quantile_crossing   = True,
    ))
    print("  ✓ Model loaded")

    results = {}
    for col, label in [("T", "Temperature"), ("RH", "Humidity"), ("CO(GT)", "CO")]:
        if col not in df_raw.columns:
            print(f"  ⚠  Column {col} not found, skipping")
            continue

        series = df_raw[col].dropna().values.astype(float)
        context = series[-(LOOKBACK_HOURS + HORIZON_HOURS):-HORIZON_HOURS]
        actual  = series[-HORIZON_HOURS:]

        context = context[-512:]   # TimesFM v2.5 context cap

        point_fcst, q_fcst = model.forecast(
            horizon = HORIZON_HOURS,
            inputs  = [context.tolist()],
        )

        preds  = np.array(point_fcst[0])[:HORIZON_HOURS]
        lower  = np.array(q_fcst[0, :HORIZON_HOURS, 1])   # 10th pctile
        upper  = np.array(q_fcst[0, :HORIZON_HOURS, 8])   # 90th pctile

        results[label] = {
            "preds":  preds,
            "lower":  lower,
            "upper":  upper,
            "actual": actual,
        }
        print(f"  ✓ {label} forecast done  |  "
              f"first 3h: {preds[:3].round(2)}")

    return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 5 — SARIMA BASELINE                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase5_sarima_forecast(df_raw):
    """
    SARIMA(1,1,1)(1,1,1,24) — seasonal period 24 = daily cycle
    Run on Temperature (T) and Humidity (RH) from the UCI dataset.
    Trains on the context window, forecasts HORIZON_HOURS steps.
    This is the statistical baseline.
    """
    banner("Phase 5 — SARIMA baseline forecast")

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    results = {}
    for col, label in [("T", "Temperature"), ("RH", "Humidity")]:
        if col not in df_raw.columns:
            continue

        series  = df_raw[col].dropna()
        context = series.iloc[-(LOOKBACK_HOURS + HORIZON_HOURS):-HORIZON_HOURS]
        actual  = series.iloc[-HORIZON_HOURS:].values

        print(f"  Fitting SARIMA for {label} ({len(context)} points) …")
        t0 = time.time()

        try:
            sarima = SARIMAX(
                context,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 24),   # 24-hour daily season
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)

            preds = sarima.forecast(steps=HORIZON_HOURS).values
            elapsed = time.time() - t0
            print(f"  ✓ {label} done  ({elapsed:.1f}s)  "
                  f"AIC: {sarima.aic:.1f}")
        except Exception as e:
            print(f"  ⚠  SARIMA failed for {label}: {e}")
            preds = np.full(HORIZON_HOURS, context.mean())

        results[label] = {"preds": preds, "actual": actual}

    return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 6 — TFT (PYTORCH-FORECASTING)                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase6_tft_forecast(df_raw):
    """
    Temporal Fusion Transformer via pytorch-forecasting library.
    Trains a small TFT on Temperature + Humidity + gas sensor columns
    from the UCI dataset.

    TFT is heavier to set up than TimesFM but:
      - Native multi-horizon forecasting
      - Handles multiple covariates (gas concentrations)
      - Gives interpretable attention / variable importance
      - Built-in quantile regression for uncertainty

    This phase is OPTIONAL and requires:
      pip install pytorch-forecasting pytorch-lightning
    """
    banner("Phase 6 — TFT (Temporal Fusion Transformer) forecast")

    try:
        import pytorch_lightning as pl
        from pytorch_forecasting import (TemporalFusionTransformer,
                                          TimeSeriesDataSet)
        from pytorch_forecasting.data import GroupNormalizer
        from pytorch_forecasting.metrics import QuantileLoss
    except ImportError:
        print("  ○ pytorch-forecasting not installed.")
        print("  ○ Run: pip install pytorch-forecasting pytorch-lightning")
        print("  ○ Skipping Phase 6.")
        return None

    TARGET = "T"          # Forecast temperature
    if TARGET not in df_raw.columns:
        print("  ⚠  Temperature column not found. Skipping TFT.")
        return None

    print("  Preparing dataset for TFT …")

    # TFT needs a time_idx (integer), group_id, and target column
    df = df_raw[[TARGET, "RH", "CO(GT)", "NOx(GT)"]].copy().dropna()
    df = df.reset_index(drop=True)

    # Clip to a manageable size for local testing
    n = min(len(df), LOOKBACK_HOURS + HORIZON_HOURS + 100)
    df = df.iloc[-n:].reset_index(drop=True)
    df["time_idx"]    = df.index
    df["group"]       = "sensor_1"
    df["temperature"] = df[TARGET].astype(float)
    df["humidity"]    = df["RH"].astype(float)
    df["co"]          = df["CO(GT)"].astype(float)
    df["nox"]         = df["NOx(GT)"].astype(float)

    max_encoder   = LOOKBACK_HOURS
    max_pred      = HORIZON_HOURS
    training_cutoff = df["time_idx"].max() - max_pred

    training = TimeSeriesDataSet(
        df[df.time_idx <= training_cutoff],
        time_idx        = "time_idx",
        target          = "temperature",
        group_ids       = ["group"],
        max_encoder_length = max_encoder,
        max_prediction_length = max_pred,
        time_varying_unknown_reals = ["temperature", "humidity", "co", "nox"],
        target_normalizer = GroupNormalizer(groups=["group"]),
        add_relative_time_idx = True,
        add_target_scales     = True,
        add_encoder_length    = True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, df, predict=True, stop_randomization=True
    )

    train_loader = training.to_dataloader(train=True,  batch_size=32, num_workers=0)
    val_loader   = validation.to_dataloader(train=False, batch_size=32, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate  = 0.03,
        hidden_size    = 32,
        attention_head_size = 4,
        dropout        = 0.1,
        hidden_continuous_size = 16,
        loss           = QuantileLoss(),
        reduce_on_plateau_patience = 4,
    )
    print(f"  ✓ TFT parameters: {tft.size() / 1e3:.1f}k")

    trainer = pl.Trainer(
        max_epochs = 5,
        gradient_clip_val = 0.1,
        enable_progress_bar = True,
        logger = False,
        enable_checkpointing = False,
        accelerator = "gpu" if __import__("torch").cuda.is_available() else "cpu",
        devices = 1,
    )
    print("  Training TFT (5 epochs — quick evaluation pass) …")
    trainer.fit(tft, train_dataloaders=train_loader,
                val_dataloaders=val_loader)

    predictions = tft.predict(val_loader, return_y=True, trainer_kwargs={"accelerator": "cpu"})
    preds  = predictions.output[0].numpy().flatten()
    actual = predictions.y[0].numpy().flatten()

    # Align lengths
    length = min(len(preds), len(actual), HORIZON_HOURS)
    preds  = preds[:length]
    actual = actual[:length]

    print(f"  ✓ TFT forecast done  |  first 3h: {preds[:3].round(2)}")
    return {"Temperature": {"preds": preds, "actual": actual}}


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 7 — EVALUATE & COMPARE                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase7_evaluate(itrans_results, timesfm_results, sarima_results, tft_results):
    banner("Phase 7 — Model comparison: MAE / RMSE / MAPE")

    all_metrics = []

    print("\n  ── Temperature forecast ──")
    actual_temp = itrans_results["actual_temp"]

    m = metrics(actual_temp, itrans_results["temp_preds"][:len(actual_temp)],
                "iTransformer")
    all_metrics.append(m)

    if timesfm_results and "Temperature" in timesfm_results:
        act = timesfm_results["Temperature"]["actual"]
        prd = timesfm_results["Temperature"]["preds"]
        length = min(len(act), len(prd))
        m = metrics(act[:length], prd[:length], "TimesFM")
        all_metrics.append(m)

    if sarima_results and "Temperature" in sarima_results:
        act = sarima_results["Temperature"]["actual"]
        prd = sarima_results["Temperature"]["preds"]
        length = min(len(act), len(prd))
        m = metrics(act[:length], prd[:length], "SARIMA")
        all_metrics.append(m)

    if tft_results and "Temperature" in tft_results:
        act = tft_results["Temperature"]["actual"]
        prd = tft_results["Temperature"]["preds"]
        length = min(len(act), len(prd))
        m = metrics(act[:length], prd[:length], "TFT")
        all_metrics.append(m)

    print("\n  ── Humidity forecast ──")
    actual_hum = itrans_results["actual_hum"]

    m = metrics(actual_hum, itrans_results["hum_preds"][:len(actual_hum)],
                "iTransformer")
    all_metrics.append({**m, "variable": "Humidity"})

    if timesfm_results and "Humidity" in timesfm_results:
        act = timesfm_results["Humidity"]["actual"]
        prd = timesfm_results["Humidity"]["preds"]
        length = min(len(act), len(prd))
        m = metrics(act[:length], prd[:length], "TimesFM")
        all_metrics.append({**m, "variable": "Humidity"})

    if sarima_results and "Humidity" in sarima_results:
        act = sarima_results["Humidity"]["actual"]
        prd = sarima_results["Humidity"]["preds"]
        length = min(len(act), len(prd))
        m = metrics(act[:length], prd[:length], "SARIMA")
        all_metrics.append({**m, "variable": "Humidity"})

    summary_df = pd.DataFrame(all_metrics)
    print(f"\n{'─'*60}")
    print(summary_df.to_string(index=False))
    print(f"{'─'*60}")

    csv_path = OUTPUT_DIR / "model_comparison_metrics.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"\n  ✓ Metrics saved → {csv_path.name}")
    return summary_df


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 8 — VISUALISATIONS                                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase8_charts(df_raw, itrans_results, timesfm_results,
                  sarima_results, metrics_df):
    banner("Phase 8 — Saving charts")

    # ── Chart 1: Forecast overlay — Temperature ───────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle("Environmental Gas Sensor Forecasting — Model Comparison\n"
                 "Dataset: UCI Air Quality (Italian city, 2004–2005)",
                 fontsize=13, fontweight="bold")

    for ax, var, actual_key, itrans_key, col_label in [
        (axes[0], "Temperature", "actual_temp", "temp_preds", "Temperature (°C)"),
        (axes[1], "Humidity",    "actual_hum",  "hum_preds",  "Relative Humidity (%)"),
    ]:
        actual = itrans_results[actual_key]
        n      = len(actual)
        x      = range(n)

        # History (last 96h for context)
        hist_col  = "T" if var == "Temperature" else "RH"
        hist_vals = df_raw[hist_col].dropna().values[-(n + 96):-n]
        ax.plot(range(-len(hist_vals), 0), hist_vals,
                color=COLORS["history"], lw=1.2, alpha=0.6, label="History")

        ax.plot(x, actual, color=COLORS["actual"],  lw=2.5,
                label="Actual", zorder=5)
        ax.plot(x, itrans_results[itrans_key][:n], color=COLORS["itrans"],
                lw=2, ls="--", label="iTransformer", zorder=4)

        if timesfm_results and var in timesfm_results:
            prd = timesfm_results[var]["preds"][:n]
            lwr = timesfm_results[var]["lower"][:n]
            upr = timesfm_results[var]["upper"][:n]
            ax.plot(x[:len(prd)], prd, color=COLORS["timesfm"],
                    lw=2, ls="-.", label="TimesFM", zorder=4)
            ax.fill_between(x[:len(prd)], lwr, upr,
                            color=COLORS["timesfm"], alpha=0.12,
                            label="TimesFM 10–90th pctile")

        if sarima_results and var in sarima_results:
            prd = sarima_results[var]["preds"][:n]
            ax.plot(x[:len(prd)], prd, color=COLORS["sarima"],
                    lw=1.8, ls=":", label="SARIMA", zorder=3)

        ax.axvline(0, color="gray", ls=":", lw=1, alpha=0.6)
        ax.set_ylabel(col_label, fontsize=11)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(True, alpha=0.2)
        ax.set_xlabel("Hours ahead", fontsize=10)

    plt.tight_layout()
    path1 = OUTPUT_DIR / "forecast_comparison_temp_hum.png"
    fig.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Chart 1 → {path1.name}")

    # ── Chart 2: CO Gas forecast (TimesFM if available) ───────────────────
    if timesfm_results and "CO" in timesfm_results:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.set_title("CO Concentration Forecast — TimesFM Zero-Shot\n"
                     "(UCI Air Quality: CO(GT) mg/m³)", fontsize=12)
        co_actual = timesfm_results["CO"]["actual"]
        co_preds  = timesfm_results["CO"]["preds"]
        co_lower  = timesfm_results["CO"]["lower"]
        co_upper  = timesfm_results["CO"]["upper"]
        n = min(len(co_actual), len(co_preds))
        x = range(n)
        ax.plot(x, co_actual[:n], color=COLORS["actual"], lw=2.5, label="Actual CO")
        ax.plot(x, co_preds[:n],  color=COLORS["timesfm"], lw=2, ls="--",
                label="TimesFM forecast")
        ax.fill_between(x, co_lower[:n], co_upper[:n],
                        color=COLORS["timesfm"], alpha=0.15, label="10–90th pctile")
        ax.set_xlabel("Hours ahead"); ax.set_ylabel("CO (mg/m³)")
        ax.legend(); ax.grid(True, alpha=0.2)
        plt.tight_layout()
        path2 = OUTPUT_DIR / "co_timesfm_forecast.png"
        fig.savefig(path2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  ✓ Chart 2 → {path2.name}")

    # ── Chart 3: Metrics bar chart ────────────────────────────────────────
    if len(metrics_df) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        fig.suptitle("Model Evaluation Metrics (MAE / RMSE / MAPE)",
                     fontsize=13, fontweight="bold")

        temp_df = metrics_df[metrics_df.get("variable", "Temperature") != "Humidity"] \
            if "variable" in metrics_df.columns else metrics_df

        palette = [COLORS["itrans"], COLORS["timesfm"],
                   COLORS["sarima"], COLORS["tft"]]

        for ax, col in zip(axes, ["MAE", "RMSE", "MAPE"]):
            if col not in metrics_df.columns:
                continue
            vals   = metrics_df[col].values
            labels = metrics_df["model"].values
            colors = [palette[i % len(palette)] for i in range(len(labels))]
            bars   = ax.bar(labels, vals, color=colors, alpha=0.85, edgecolor="white")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005 * max(vals),
                        f"{v:.3f}", ha="center", va="bottom", fontsize=9)
            ax.set_title(col, fontsize=12, fontweight="bold")
            ax.set_ylabel("Lower is better")
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(axis="x", rotation=15)

        plt.tight_layout()
        path3 = OUTPUT_DIR / "metrics_comparison.png"
        fig.savefig(path3, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  ✓ Chart 3 → {path3.name}")

    print(f"\n  All outputs in: {OUTPUT_DIR}/")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN ORCHESTRATOR                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    start = time.time()

    print("\n" + "═" * 60)
    print("  ENVIRONMENTAL GAS SENSOR FORECASTING TEST")
    print("  iTransformer trains from scratch on UCI Air Quality data")
    print("═" * 60)
    print(f"  Script dir : {SCRIPT_DIR}")
    print(f"  Output dir : {OUTPUT_DIR}")
    # print(f"  Model path : {MODEL_PATH.name}")
    # print(f"  Meta path  : {META_PATH.name}")
    print("═" * 60)

    # Phase 0 — dependency check
    available = phase0_check_deps()

    # Phase 1 — get data
    df_raw = phase1_get_data()

    # Phase 2 — load model
    model, metadata, device = phase2_load_model_files()

    # # Phase 3 — iTransformer inference
    # itrans_results = phase3_itransformer_forecast(df_raw, model, metadata, device)
    
    # Phase 3 — Train iTransformer on UCI data, then predict
    print("\n  ℹ  Phase 3 will TRAIN the iTransformer from scratch.")
    print("     This takes ~2-5 min on CPU, ~30s on GPU.")
    itrans_results = phase3_itransformer_forecast(df_raw, model, metadata, device)

    # Phase 4 — TimesFM (if installed)
    timesfm_results = None
    if available.get("timesfm", False):
        timesfm_results = phase4_timesfm_forecast(df_raw)
    else:
        print("\n  [Phase 4] TimesFM skipped — not installed")

    # Phase 5 — SARIMA
    sarima_results = phase5_sarima_forecast(df_raw)

    # Phase 6 — TFT (if installed)
    tft_results = None
    if available.get("pytorch_forecasting", False):
        tft_results = phase6_tft_forecast(df_raw)
    else:
        print("\n  [Phase 6] TFT skipped — pytorch-forecasting not installed")

    # Phase 7 — Evaluate
    metrics_df = phase7_evaluate(itrans_results, timesfm_results,
                                  sarima_results, tft_results)

    # Phase 8 — Charts
    phase8_charts(df_raw, itrans_results, timesfm_results,
                  sarima_results, metrics_df)

    elapsed = time.time() - start
    banner(f"COMPLETE  —  {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print("  Output files:")
    for f in sorted(OUTPUT_DIR.glob("*")):
        size = f.stat().st_size // 1024
        print(f"    {f.name:<45}  {size:>5} KB")
    print()


if __name__ == "__main__":
    main()