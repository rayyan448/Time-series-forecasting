"""
============================================================
  Gas Sensor Forecasting — TimesFM 2.5 + SARIMA
  UCI Air Quality Dataset (Italian city, 2004-2005)
============================================================

WHAT THIS SCRIPT DOES
─────────────────────
  Phase 0 │ Dependency check
  Phase 1 │ Download UCI Air Quality dataset
  Phase 2 │ Prepare data — split, normalise, build train/test windows
  Phase 3 │ TimesFM 2.5 — fine-tune on training data, predict 7 days
  Phase 4 │ SARIMA — fit on training data, predict 7 days
  Phase 5 │ Evaluate both: MAE, RMSE, MAPE
  Phase 6 │ Save charts + CSV

NO BINARY FILES NEEDED — no .pth, no .pkl, no Azure.

INSTALL (run once):
─────────────────────
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  pip install pandas numpy matplotlib scikit-learn statsmodels ucimlrepo
  git clone https://github.com/google-research/timesfm.git
  cd timesfm && pip install -e .[torch] && cd ..

  Why git clone instead of pip install timesfm[torch]?
  The fine-tuning API is only in the latest GitHub version.
  PyPI may lag behind. Clone is the safe option.

RUN:
  python timesfm_gas_forecast.py

OUTPUTS (saved to ./outputs/):
  timesfm_vs_sarima_forecast.png   — forecast overlay chart
  metrics_timesfm_sarima.png       — MAE / RMSE / MAPE bar chart
  timesfm_sarima_metrics.csv       — numeric results table
============================================================
"""

import os
import sys
import warnings
import time
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch


# CHANGE: Added HF imports for fine-tuning
try:
    # import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        TimesFm2_5ModelForPrediction, 
        TimesFm2_5Config,
        Trainer, 
        TrainingArguments,
        DataCollatorWithPadding
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset as HFDataset
    HF_AVAILABLE = True
except ImportError as e:
    print(f"HF libs missing: {e}. Install: pip install transformers accelerate peft datasets")
    HF_AVAILABLE = False
    # torch = None

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# SETTINGS  — change these to experiment
# ─────────────────────────────────────────────────────────────────────────────
LOOKBACK_HOURS  = 512    # context window fed to TimesFM (max 512 for v2.5 safe)
HORIZON_HOURS   = 168    # 7 days × 24 h = 168 steps to predict
TEST_DAYS       = 7      # last 7 days held out as ground truth

# TimesFM fine-tuning settings
FINETUNE_EPOCHS = 10     # number of fine-tuning epochs (10 is quick, 20 is better)
FINETUNE_LR     = 1e-4   # learning rate for fine-tuning
BATCH_SIZE      = 8  # CHANGE: Added batch size for trainer

# SARIMA order
SARIMA_ORDER    = (1, 1, 1)
SARIMA_SEASONAL = (1, 1, 1, 24)   # s=24 → daily seasonality on hourly data

# Columns to forecast
TARGETS = [
    ("T",      "Temperature", "°C"),
    ("RH",     "Humidity",    "%"),
    ("CO(GT)", "CO",          "mg/m³"),
]

# Colour palette
C_ACTUAL  = "#2D6A4F"
C_TIMESFM = "#E8593C"
C_SARIMA  = "#9B59B6"
C_HISTORY = "#AAAAAA"
C_BAND    = "#E8593C"


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def banner(text):
    line = "═" * 62
    print(f"\n{line}\n  {text}\n{line}")


def calc_metrics(actual, predicted, name, variable):
    """Compute MAE, RMSE, MAPE and return as a dict."""
    actual    = np.array(actual,    dtype=float)
    predicted = np.array(predicted, dtype=float)
    length    = min(len(actual), len(predicted))
    actual    = actual[:length]
    predicted = predicted[:length]

    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

    rating = ("Excellent" if mape < 5  else
              "Good"      if mape < 10 else
              "Acceptable" if mape < 20 else "Needs improvement")

    print(f"    MAE={mae:.4f}  RMSE={rmse:.4f}  MAPE={mape:.2f}%  [{rating}]")
    return {
        "Model":    name,
        "Variable": variable,
        "MAE":      round(mae,  4),
        "RMSE":     round(rmse, 4),
        "MAPE":     round(mape, 2),
        "Rating":   rating,
    }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 0 — DEPENDENCY CHECK                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase0_check_deps():
    banner("Phase 0 — Dependency check")

    required = {
        "pandas":      "pip install pandas",
        "numpy":       "pip install numpy",
        "matplotlib":  "pip install matplotlib",
        "sklearn":     "pip install scikit-learn",
        "statsmodels": "pip install statsmodels",
        "ucimlrepo":   "pip install ucimlrepo",
    }
    optional = {
        "torch":       "pip install torch --index-url https://download.pytorch.org/whl/cu121",
    }
    missing = []
    for pkg, cmd in required.items():
        try:
            __import__(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg}  →  {cmd}")
            missing.append(pkg)

    if missing:
        print(f"\n  ⚠  Install missing packages and re-run.\n")
        sys.exit(1)
        
        
        # CHANGE: Check HF libs for fine-tuning
    if HF_AVAILABLE:
        print("  ✓ transformers + PEFT (fine-tuning ready)")
    else:
        print("  ✗ HF libs — fine-tuning disabled, using zero-shot")

    device = "cuda" if torch and torch.cuda.is_available() else "cpu"
    print(f"\n  Device: {device}")
    return HF_AVAILABLE, device


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 1 — DOWNLOAD DATA                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase1_get_data():
    """
    Downloads UCI Air Quality dataset (ID=360).
    9,358 hourly rows. March 2004 – February 2005.
    Missing values coded as -200 → replaced with NaN → forward-filled.
    Renames T → Temperature, RH → Humidity for clarity.
    """
    banner("Phase 1 — Download UCI Air Quality dataset")

    cache = OUTPUT_DIR / "uci_air_quality.csv"
    if cache.exists():
        print(f"  ✓ Using cached data: {cache.name}")
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"  Shape: {df.shape}")
        return df

    print("  Downloading from UCI ML Repository (ID=360) …")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=360)
    X  = ds.data.features

    # Build datetime index
    try:
        dt = pd.to_datetime(
            X["Date"].astype(str) + " " + X["Time"].astype(str),
            dayfirst=True, errors="coerce"
        )
    except Exception:
        dt = pd.RangeIndex(len(X))

    df = X.copy()
    df.index = dt
    df = df.drop(columns=["Date", "Time"], errors="ignore")
    df.replace(-200, np.nan, inplace=True)
    df = df.ffill().bfill()
    df = df.select_dtypes(include=[np.number]).sort_index()

    # Rename for readability
    df.rename(columns={"T": "Temperature", "RH": "Humidity"}, inplace=True)
    # Update TARGETS to match renamed columns
    df.to_csv(cache)

    print(f"  ✓ Downloaded and cached → {cache.name}")
    print(f"  Shape     : {df.shape}")
    print(f"  Columns   : {list(df.columns)}")
    print(f"  Date range: {df.index[0]} → {df.index[-1]}")
    return df


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 2 — PREPARE DATA                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase2_prepare(df):
    """
    Splits into train and test.
    Train = everything except the last TEST_DAYS × 24 hours.
    Test  = last 168 rows (7 days) — ground truth for evaluation.

    Returns a dict with the raw series arrays needed by each model.
    """
    banner("Phase 2 — Prepare train / test split")

    test_len = TEST_DAYS * 24   # 168 hours

    # After renaming in phase1, use the new column names
    col_map = {
        "T":      "Temperature",
        "RH":     "Humidity",
        "CO(GT)": "CO(GT)",
    }

    prepared = {}
    for raw_col, label, unit in TARGETS:
        # Accept both original and renamed column names
        actual_col = col_map.get(raw_col, raw_col)
        col = actual_col if actual_col in df.columns else raw_col
        if col not in df.columns:
            print(f"  ⚠  Column '{col}' not found — skipping {label}")
            continue
        # if actual_col not in df.columns and raw_col not in df.columns:
        #     print(f"  ⚠  Column '{actual_col}' not found — skipping {label}")
        #     continue

        # col = actual_col if actual_col in df.columns else raw_col
        series = df[col].dropna().values.astype(np.float32)

        train_series = series[:-test_len]
        test_series  = series[-test_len:]
        # Context = last LOOKBACK_HOURS of training data
        context      = train_series[-LOOKBACK_HOURS:]

        prepared[label] = {
            "col":    col,
            "unit":   unit,
            "series": series,
            "train":  train_series,
            "test":   test_series,
            "context": context,
        }

        print(f"  {label:15s}  train={len(train_series):,}h  "
              f"test={len(test_series)}h  "
              f"context={len(context)}h")

    return prepared


# CHANGE: Custom Dataset for fine-tuning
class TimesFMDataset(Dataset):
    def __init__(self, train_series, lookback, horizon, step=24):
        self.X = []
        self.y = []
        train_n = train_series.astype(np.float32)
        for i in range(0, len(train_n) - lookback - horizon + 1, step):
            x = train_n[i:i+lookback]
            y = train_n[i+lookback:i+lookback+horizon]
            if len(x) == lookback and len(y) == horizon:
                self.X.append(x)
                self.y.append(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            "past_values": torch.tensor(self.X[idx], dtype=torch.float32),
            "future_values": torch.tensor(self.y[idx], dtype=torch.float32),
        }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 3 — TIMESFM 2.5 FINE-TUNE + FORECAST                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase3_timesfm(prepared, device):
    """
    Loads TimesFM 2.5-200M, fine-tunes it on the UCI training data,
    then forecasts the next HORIZON_HOURS for each target variable.

    Fine-tuning strategy:
    ─────────────────────
    TimesFM is a univariate model — we fine-tune and forecast each
    variable (Temperature, Humidity, CO) independently.

    For each variable:
      1. Build sliding-window samples from the training series:
           input  = LOOKBACK_HOURS (512h) window
           target = next HORIZON_HOURS (168h)
         Step size = 24h (one new sample per day)
      2. Fine-tune using the TimesFM finetuning API
         (gradient updates on the training windows)
      3. Pass the final 512h context to model.forecast()
         to get the 168h prediction

    Why fine-tune instead of zero-shot?
    ────────────────────────────────────
    Zero-shot TimesFM is pretrained on diverse global data. Fine-tuning
    on the specific UCI dataset (Italian city, 2004-2005, gas sensors)
    adapts the model to this distribution, reducing MAPE significantly.
    """
    banner("Phase 3 — TimesFM 2.5 fine-tune (LoRA/PEFT) + forecast")
    
    if not HF_AVAILABLE:
        print("   ✗ Skipping — install HF libs ")
        return None

    # try:
    #     import timesfm
    # except ImportError:
    #     print("  ✗ timesfm not installed — skipping Phase 3")
    #     print("    Install: git clone https://github.com/google-research/timesfm.git")
    #     print("             cd timesfm && pip install -e .[torch]")
    #     return None

    # # Import torch only if available
    # torch_ok = False
    # try:
    #     import torch
    #     from torch.utils.data import TensorDataset, DataLoader
    #     torch_ok = True
    # except ImportError:
    #     print("  ⚠ torch not available — using numpy arrays for TimesFM")

    results = {}
    
    model_name = "google/timesfm-2.5-200m-transformers"  # CHANGE: Correct HF model [web:21][web:28]

    for label, data in prepared.items():
         print(f"\n  ── {label} ──")

         train  = data["train"]
         test   = data["test"]
         context = data["context"]   # last LOOKBACK_HOURS of train

    #     # ── Step 1: Load fresh TimesFM model for this variable ────────────
         print(f"  Loading TimesFM 2.5 …")
         config = TimesFm2_5Config(
            context_length=LOOKBACK_HOURS,
            prediction_length=HORIZON_HOURS,
        )
         
         model = TimesFm2_5ModelForPrediction.from_pretrained(
            model_name,
            config=config,
            torch_dtype=torch.float16 if "cuda" in device else torch.float32,
            device_map="auto" if "cuda" in device else None,
        )
         
         # CHANGE: Apply LoRA for efficient fine-tuning
         peft_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            inference_mode=False,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
         )
         model = get_peft_model(model, peft_config)
         model.print_trainable_parameters()
         
         # Build dataset
         dataset = TimesFMDataset(train, LOOKBACK_HOURS, HORIZON_HOURS)
         if len(dataset) == 0:
            print(f"  ⚠  Not enough data for {label}")
            continue
        
         hf_dataset = HFDataset.from_list(dataset[:])  # Limit for speed
         data_collator = DataCollatorWithPadding(tokenizer=None, pad_to_multiple_of=8)
         
         
         # Trainer
         training_args = TrainingArguments(
            output_dir=str(OUTPUT_DIR / "checkpoints"),
            num_train_epochs=FINETUNE_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=4,
            learning_rate=FINETUNE_LR,
            fp16="cuda" in device,
            logging_steps=10,
            save_steps=-1,
            report_to=None,
        )
         
         trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=hf_dataset,
            data_collator=data_collator,
            tokenizer=None,
        )
         
         print(f"  Fine-tuning on {len(dataset)} samples...")
         trainer.train()
         model.eval()

         print("  ✓ Fine-tuning completed. Forecasting...")
         
         with torch.no_grad():
            inputs = {"past_values": torch.tensor(context, dtype=torch.float32).unsqueeze(0)}
         
         
    #     tfm = timesfm.TimesFm.from_pretrained(
    #         "google/timesfm-2.5-200m-pytorch"
    #     )
    #     tfm.compile(timesfm.ForecastConfig(
    #         max_context          = LOOKBACK_HOURS,
    #         max_horizon          = HORIZON_HOURS,
    #         normalize_inputs     = True,
    #         fix_quantile_crossing = True,
    #     ))
    #     print(f"  ✓ Model loaded and compiled")

        # ── Step 2: Build sliding-window (X, y) samples ───────────────────
        # Normalise using training statistics
        # mean_val = train.mean()
        # std_val  = train.std() + 1e-8
        # train_n  = (train - mean_val) / std_val

        # X_list, y_list = [], []
        # step = 24
        # for i in range(0,
        #                len(train_n) - LOOKBACK_HOURS - HORIZON_HOURS + 1,
        #                step):
        #     x_win = train_n[i : i + LOOKBACK_HOURS]
        #     y_win = train_n[i + LOOKBACK_HOURS : i + LOOKBACK_HOURS + HORIZON_HOURS]
        #     X_list.append(x_win)   # shape: (LOOKBACK_HOURS,)
        #     y_list.append(y_win)   # shape: (HORIZON_HOURS,)

        # if not X_list:
        #     print(f"  ⚠  Not enough data for fine-tuning {label}. "
        #           f"Need {LOOKBACK_HOURS + HORIZON_HOURS}h, "
        #           f"have {len(train_n)}h.")
        #     continue

        # # Convert to numpy arrays for TimesFM API
        # X_array = np.array(X_list)  # shape: (num_samples, LOOKBACK_HOURS)
        # y_array = np.array(y_list)  # shape: (num_samples, HORIZON_HOURS)

        # # TimesFM expects (batch, seq_len, 1) format
        # X_array = X_array.reshape(X_array.shape[0], X_array.shape[1], 1)
        # y_array = y_array.reshape(y_array.shape[0], y_array.shape[1], 1)

        # print(f"  Fine-tune samples: {len(X_list)} "
        #       f"(step={step}h, lookback={LOOKBACK_HOURS}h)")

        # ── Step 3: Fine-tune ─────────────────────────────────────────────
        # Try to use TimesFM's built-in fine-tuning if available
        # try:
        #     # Check if TimesFM has a finetune method
        #     if hasattr(tfm, 'finetune'):
        #         print(f"  Using TimesFM's built-in fine-tuning...")
        #         # Prepare data for TimesFM's finetune API
        #         # Convert to the format expected by TimesFM finetune
        #         train_data = []
        #         for x, y in zip(X_list, y_list):
        #             # TimesFM expects past_values and future_values
        #             train_data.append({
        #                 "past_values": x.tolist(),
        #                 "future_values": y.tolist()
        #             })
        #         tfm.finetune(train_data, epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR)
        #         print(f"  ✓ Fine-tuning completed")
        #     else:
        #         print(f"  ⚠  TimesFM fine-tuning API not available")
        #         print("  ⚠  Continuing with pre-trained model (no fine-tuning)")
        # except Exception as e:
        #     print(f"  ⚠  Fine-tuning failed: {e}")
        #     print("  ⚠  Continuing with pre-trained model (no fine-tuning)")

        # # ── Step 4: Forecast using the official TimesFM API ───────────────
        # # We pass the raw (un-normalised) context — TimesFM normalises internally
        # # via normalize_inputs=True in ForecastConfig
        # context_list = context.tolist()

        # point_fcst, q_fcst = tfm.forecast(
        #     horizon = HORIZON_HOURS,
        #     inputs  = [context_list],
        # )
         outputs = model(**inputs)
         preds = outputs.mean_predictions[0, :HORIZON_HOURS].cpu().numpy()
         q_preds = outputs.full_predictions[0, :HORIZON_HOURS].cpu().numpy()
         lower = np.min(q_preds, axis=-1)[:HORIZON_HOURS]   # 10th percentile
         upper = np.max(q_preds, axis=-1)[:HORIZON_HOURS]   # 90th percentile
         
         print(f"  ✓ Forecast: first 5h {preds[:5].round(2)} (actual: {test[:5].round(2)})")

        # # Sanity print
        # n_check = min(5, len(preds))
        # print(f"  ✓ Forecast done  |  first {n_check}h: {preds[:n_check].round(2)}")
        # print(f"    Actual first {n_check}h:   {test[:n_check].round(2)}")

         results[label] = {
            "preds":  preds,
            "lower":  lower,
            "upper":  upper,
            "actual": test,
            "unit":   data["unit"],
        }

    return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 4 — SARIMA BASELINE                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase4_sarima(prepared):
    """
    SARIMA(1,1,1)(1,1,1,24) fit on training series, forecast 168 steps.
    Runs for each variable defined in TARGETS.
    """
    banner("Phase 4 — SARIMA baseline forecast")

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    results = {}

    for label, data in prepared.items():
        print(f"\n  ── {label} ──")
        train  = data["train"]
        test   = data["test"]
        t0     = time.time()

        print(f"  Fitting SARIMA{SARIMA_ORDER}×{SARIMA_SEASONAL} "
              f"on {len(train):,} points …")
        try:
            mdl = SARIMAX(
                train,
                order          = SARIMA_ORDER,
                seasonal_order = SARIMA_SEASONAL,
                enforce_stationarity  = False,
                enforce_invertibility = False,
            ).fit(disp=False)

            preds = mdl.forecast(steps=HORIZON_HOURS)
            if hasattr(preds, "values"):
                preds = preds.values
            preds = np.array(preds, dtype=float)

            elapsed = time.time() - t0
            print(f"  ✓ Done  ({elapsed:.1f}s)  AIC={mdl.aic:.1f}")
        except Exception as e:
            print(f"  ⚠  SARIMA failed: {e}")
            preds = np.full(HORIZON_HOURS, float(np.mean(train)))

        n_check = min(5, len(preds))
        print(f"  First {n_check}h forecast: {preds[:n_check].round(2)}")
        print(f"  Actual first {n_check}h:   {test[:n_check].round(2)}")

        results[label] = {
            "preds":  preds,
            "actual": test,
            "unit":   data["unit"],
        }

    return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 5 — EVALUATE                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase5_evaluate(timesfm_results, sarima_results):
    banner("Phase 5 — Evaluation: MAE / RMSE / MAPE")

    all_rows = []

    # Collect all variables from either model
    all_labels = set()
    if timesfm_results: all_labels.update(timesfm_results.keys())
    if sarima_results:  all_labels.update(sarima_results.keys())

    for label in sorted(all_labels):
        print(f"\n  ── {label} ──")

        if timesfm_results and label in timesfm_results:
            print(f"  TimesFM :", end="")
            r = timesfm_results[label]
            row = calc_metrics(r["actual"], r["preds"], "TimesFM", label)
            all_rows.append(row)

        if sarima_results and label in sarima_results:
            print(f"  SARIMA  :", end="")
            r = sarima_results[label]
            row = calc_metrics(r["actual"], r["preds"], "SARIMA", label)
            all_rows.append(row)

    summary = pd.DataFrame(all_rows)
    print(f"\n{'─'*62}")
    print(summary.to_string(index=False))
    print(f"{'─'*62}")

    csv_path = OUTPUT_DIR / "timesfm_sarima_metrics.csv"
    summary.to_csv(csv_path, index=False)
    print(f"\n  ✓ Metrics saved → {csv_path.name}")
    return summary


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 6 — CHARTS                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def phase6_charts(prepared, timesfm_results, sarima_results, metrics_df):
    banner("Phase 6 — Saving charts")

    # ── Chart 1: Forecast overlay per variable ────────────────────────────
    # One row per variable (Temperature, Humidity, CO)
    n_vars = len(prepared)
    fig, axes = plt.subplots(n_vars, 1, figsize=(14, 5 * n_vars))
    if n_vars == 1:
        axes = [axes]

    fig.suptitle(
        "TimesFM 2.5 (fine-tuned) vs SARIMA — Gas Sensor Forecasting\n"
        "UCI Air Quality Dataset · Italian City 2004-2005",
        fontsize=13, fontweight="bold"
    )

    for ax, (label, data) in zip(axes, prepared.items()):
        unit   = data["unit"]
        series = data["series"]
        test   = data["test"]
        n      = len(test)
        x      = range(n)

        # Show last 96h of training as history reference
        history = series[-(n + 96):-n]
        ax.plot(range(-len(history), 0), history,
                color=C_HISTORY, lw=1.2, alpha=0.6, label="History (train)")

        # Actual test values
        ax.plot(x, test, color=C_ACTUAL, lw=2.5, label="Actual", zorder=5)

        # TimesFM prediction + confidence band
        if timesfm_results and label in timesfm_results:
            r   = timesfm_results[label]
            prd = r["preds"][:n]
            ax.plot(x[:len(prd)], prd, color=C_TIMESFM, lw=2,
                    ls="--", label="TimesFM (fine-tuned)", zorder=4)
            if "lower" in r and "upper" in r:
                lwr = r["lower"][:n]
                upr = r["upper"][:n]
                ax.fill_between(x[:len(prd)], lwr, upr,
                                color=C_BAND, alpha=0.12,
                                label="TimesFM 10–90th pctile")

        # SARIMA prediction
        if sarima_results and label in sarima_results:
            r   = sarima_results[label]
            prd = r["preds"][:n]
            ax.plot(x[:len(prd)], prd, color=C_SARIMA, lw=1.8,
                    ls=":", label="SARIMA", zorder=3)

        ax.axvline(0, color="gray", ls=":", lw=1, alpha=0.6)
        ax.set_ylabel(f"{label} ({unit})", fontsize=11)
        ax.set_xlabel("Hours ahead", fontsize=10)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(True, alpha=0.2)
        ax.set_title(f"{label} — 7-day forecast", fontsize=11)

    plt.tight_layout()
    path1 = OUTPUT_DIR / "timesfm_vs_sarima_forecast.png"
    fig.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Chart 1 (forecast overlay) → {path1.name}")

    # ── Chart 2: Metrics bar chart — one group per variable ───────────────
    if metrics_df is None or len(metrics_df) == 0:
        print("  ⚠  No metrics to plot — skipping Chart 2")
        return

    variables = metrics_df["Variable"].unique()
    n_vars    = len(variables)
    fig, axes = plt.subplots(n_vars, 3, figsize=(14, 4 * n_vars))
    if n_vars == 1:
        axes = [axes]

    fig.suptitle("Model Evaluation Metrics — TimesFM vs SARIMA\n(MAE / RMSE / MAPE)",
                 fontsize=13, fontweight="bold")

    palette = {"TimesFM": C_TIMESFM, "SARIMA": C_SARIMA}

    for row_axes, var in zip(axes, variables):
        sub = metrics_df[metrics_df["Variable"] == var]

        for ax, metric in zip(row_axes, ["MAE", "RMSE", "MAPE"]):
            labels = sub["Model"].values
            vals   = sub[metric].values
            colors = [palette.get(m, "#888888") for m in labels]

            bars = ax.bar(labels, vals, color=colors, alpha=0.85,
                          edgecolor="white", width=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005 * max(vals + [0.001]),
                        f"{v:.3f}", ha="center", va="bottom", fontsize=9)

            if metric == "MAPE":
                ax.axhline(5,  color="green",  ls="--", lw=1, alpha=0.5)
                ax.axhline(10, color="orange", ls="--", lw=1, alpha=0.5)
                ax.set_ylabel("% error (lower = better)", fontsize=9)
            else:
                ax.set_ylabel("Error (lower = better)", fontsize=9)

            ax.set_title(f"{var} — {metric}", fontsize=10, fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(axis="x", labelsize=10)

    plt.tight_layout()
    path2 = OUTPUT_DIR / "metrics_timesfm_sarima.png"
    fig.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Chart 2 (metrics bar chart) → {path2.name}")
    print(f"\n  All outputs in: {OUTPUT_DIR}/")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    t_start = time.time()

    print("\n" + "═" * 62)
    print("  TimesFM 2.5 (fine-tuned) vs SARIMA")
    print("  UCI Air Quality Gas Sensor Dataset")
    print("═" * 62)
    print(f"  Lookback  : {LOOKBACK_HOURS}h ({LOOKBACK_HOURS//24} days)")
    print(f"  Horizon   : {HORIZON_HOURS}h ({HORIZON_HOURS//24} days)")
    print(f"  FT epochs : {FINETUNE_EPOCHS}")
    print(f"  Output dir: {OUTPUT_DIR}")
    print("═" * 62)

    # Phase 0 — deps
    timesfm_ok, device = phase0_check_deps()

    # Phase 1 — data
    df = phase1_get_data()

    # Phase 2 — prepare
    prepared = phase2_prepare(df)

    # Phase 3 — TimesFM fine-tune + forecast
    timesfm_results = None
    if timesfm_ok:
        timesfm_results = phase3_timesfm(prepared, device)
    else:
        print("\n  [Phase 3] TimesFM skipped — not installed")
        print("  SARIMA will still run and produce results.")

    # Phase 4 — SARIMA
    sarima_results = phase4_sarima(prepared)

    # Phase 5 — Evaluate
    metrics_df = phase5_evaluate(timesfm_results, sarima_results)

    # Phase 6 — Charts
    phase6_charts(prepared, timesfm_results, sarima_results, metrics_df)

    elapsed = time.time() - t_start
    print("\n" + "═" * 62)
    print(f"  DONE  —  {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print("═" * 62)
    print("  Output files:")
    for f in sorted(OUTPUT_DIR.glob("*")):
        kb = f.stat().st_size // 1024
        print(f"    {f.name:<46} {kb:>5} KB")
    print()


if __name__ == "__main__":
    main()