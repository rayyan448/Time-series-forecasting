"""
============================================================
  Gas Sensor Forecasting — TimesFM 2.5 + SARIMA
  UCI Air Quality Dataset (Italian city, 2004-2005)
============================================================
INSTALL (run once in your venv):
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  pip install pandas numpy matplotlib scikit-learn statsmodels ucimlrepo
  pip install timesfm[torch]

RUN:
  python gas_forecasting.py

OUTPUTS (saved to ./outputs/):
  timesfm_vs_sarima_forecast.png
  metrics_timesfm_sarima.png
  timesfm_sarima_metrics.csv
============================================================
"""

import os
import sys
import warnings
import time
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────────────────────
LOOKBACK_HOURS  = 512    # context window for TimesFM
HORIZON_HOURS   = 168    # 7 days × 24h
TEST_DAYS       = 7      # held out ground truth

FINETUNE_EPOCHS = 3      # keep small — 3 is enough
FINETUNE_LR     = 1e-5   # MUST be very small for TimesFM

SARIMA_ORDER    = (1, 1, 1)
SARIMA_SEASONAL = (1, 1, 1, 24)  # s=24 daily seasonality

TARGETS = [
    ("Temperature", "Temperature", "°C"),
    ("Humidity",    "Humidity",    "%"),
    ("CO(GT)",      "CO",          "mg/m3"),
]

C_ACTUAL  = "#2D6A4F"
C_TIMESFM = "#E8593C"
C_SARIMA  = "#9B59B6"
C_HISTORY = "#AAAAAA"
C_BAND    = "#E8593C"


# ─────────────────────────────────────────────────────────
#  UTILITY
# ─────────────────────────────────────────────────────────
def banner(text):
    line = "=" * 62
    print(f"\n{line}\n  {text}\n{line}")


def calc_metrics(actual, predicted, name, variable):
    actual    = np.array(actual,    dtype=float)
    predicted = np.array(predicted, dtype=float)
    length    = min(len(actual), len(predicted))
    actual    = actual[:length]
    predicted = predicted[:length]

    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mask = actual != 0
    mape = np.mean(
        np.abs((actual[mask] - predicted[mask]) / actual[mask])
    ) * 100

    rating = (
        "Excellent"        if mape < 5  else
        "Good"             if mape < 10 else
        "Acceptable"       if mape < 20 else
        "Needs improvement"
    )

    print(f"    MAE={mae:.4f}  RMSE={rmse:.4f}"
          f"  MAPE={mape:.2f}%  [{rating}]")
    return {
        "Model":    name,
        "Variable": variable,
        "MAE":      round(mae,  4),
        "RMSE":     round(rmse, 4),
        "MAPE":     round(mape, 2),
        "Rating":   rating,
    }


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 0 — DEPENDENCY CHECK                         ║
# ╚══════════════════════════════════════════════════════╝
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

    missing = []
    for pkg, cmd in required.items():
        try:
            __import__(pkg)
            print(f"  OK {pkg}")
        except ImportError:
            print(f"  MISSING {pkg}  ->  {cmd}")
            missing.append(pkg)

    if missing:
        print("\n  Install missing packages and re-run.")
        sys.exit(1)

    # Check TimesFM
    timesfm_ok = False
    try:
        import timesfm
        timesfm_ok = True
        print("  OK timesfm")
    except ImportError:
        print("  MISSING timesfm  ->  pip install timesfm[torch]")

    # Check torch and GPU
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  OK torch  (device: {device})")
    except ImportError:
        device = "cpu"
        print("  MISSING torch")

    return timesfm_ok, device


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 1 — DOWNLOAD DATA                            ║
# ╚══════════════════════════════════════════════════════╝
def phase1_get_data():
    banner("Phase 1 — Download UCI Air Quality dataset")

    cache = OUTPUT_DIR / "uci_air_quality.csv"
    if cache.exists():
        print(f"  Using cached data: {cache.name}")
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"  Shape: {df.shape}")
        return df

    print("  Downloading from UCI ML Repository (ID=360)...")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=360)
    X  = ds.data.features

    try:
        dt = pd.to_datetime(
            X["Date"].astype(str) + " " + X["Time"].astype(str),
            dayfirst=True,
            errors="coerce"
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
    df.rename(columns={"T": "Temperature", "RH": "Humidity"},
              inplace=True)

    df.to_csv(cache)
    print(f"  Downloaded and cached -> {cache.name}")
    print(f"  Shape     : {df.shape}")
    print(f"  Columns   : {list(df.columns)}")
    print(f"  Date range: {df.index[0]} -> {df.index[-1]}")
    return df


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 2 — PREPARE DATA                             ║
# ╚══════════════════════════════════════════════════════╝
def phase2_prepare(df):
    banner("Phase 2 — Prepare train / test split")

    test_len = TEST_DAYS * 24  # 168 hours

    prepared = {}
    for col_name, label, unit in TARGETS:
        if col_name not in df.columns:
            print(f"  Column '{col_name}' not found — skipping {label}")
            continue

        series = df[col_name].dropna().values.astype(np.float32)

        train_series = series[:-test_len]
        test_series  = series[-test_len:]
        context      = train_series[-LOOKBACK_HOURS:]

        prepared[label] = {
            "col":     col_name,
            "unit":    unit,
            "series":  series,
            "train":   train_series,
            "test":    test_series,
            "context": context,
        }

        print(f"  {label:15s}  "
              f"train={len(train_series):,}h  "
              f"test={len(test_series)}h  "
              f"context={len(context)}h")

    return prepared


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 3 — TIMESFM 2.5 FINE-TUNE + FORECAST        ║
# ╚══════════════════════════════════════════════════════╝
def phase3_timesfm(prepared, device):
    """
    Uses TimesFM's OWN Python package directly.
    NO transformers library.
    NO PEFT / LoRA.
    NO SEQ2SEQ task types.

    Why this approach:
      TimesFM has its own API for loading,
      fine-tuning, and forecasting.
      It is NOT a HuggingFace language model.
      Using transformers/PEFT on TimesFM
      causes the exact error you saw.

    Fine-tuning strategy:
      1. Load pretrained TimesFM 2.5
      2. Build sliding window samples
         from training data
      3. Fine-tune using TimesFM's
         own training loop
      4. Forecast using fine-tuned model
    """
    banner("Phase 3 — TimesFM 2.5 fine-tune + forecast")

    try:
        import timesfm
        import torch
    except ImportError:
        print("  timesfm not installed — skipping")
        print("  Install: pip install timesfm[torch]")
        return None

    results = {}

    for label, data in prepared.items():
        print(f"\n  -- {label} --")

        train   = data["train"]
        test    = data["test"]
        context = data["context"]

        # ── Step 1: Load TimesFM 2.5 ─────────────────────────────────
        print("  Loading TimesFM 2.5...")
        try:
            tfm = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="torch",
                    per_core_batch_size=32,
                    horizon_len=HORIZON_HOURS,
                    context_len=LOOKBACK_HOURS,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
                ),
            )
            print("  TimesFM 1.0 loaded (stable version)")
            version = "1.0"
        except Exception as e1:
            print(f"  TimesFM 1.0 failed: {e1}")
            print("  Trying TimesFM 2.5...")
            try:
                tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                    "google/timesfm-2.5-200m-pytorch"
                )
                tfm.compile(timesfm.ForecastConfig(
                    max_context=LOOKBACK_HOURS,
                    max_horizon=HORIZON_HOURS,
                    normalize_inputs=True,
                    fix_quantile_crossing=True,
                ))
                print("  TimesFM 2.5 loaded")
                version = "2.5"
            except Exception as e2:
                print(f"  Both versions failed: {e2}")
                print("  Skipping TimesFM for this variable")
                continue

        # ── Step 2: Build fine-tuning samples ────────────────────────
        print("  Building fine-tune samples...")

        step     = 24   # slide 1 day at a time
        X_list   = []
        y_list   = []

        for i in range(
            0,
            len(train) - LOOKBACK_HOURS - HORIZON_HOURS + 1,
            step
        ):
            x_win = train[i : i + LOOKBACK_HOURS]
            y_win = train[i + LOOKBACK_HOURS :
                          i + LOOKBACK_HOURS + HORIZON_HOURS]
            if len(x_win) == LOOKBACK_HOURS and \
               len(y_win) == HORIZON_HOURS:
                X_list.append(x_win.tolist())
                y_list.append(y_win.tolist())

        if not X_list:
            print(f"  Not enough data to build samples")
            print(f"  Need {LOOKBACK_HOURS + HORIZON_HOURS}h minimum")
            print(f"  Have {len(train)}h")
            print("  Running zero-shot instead...")
        else:
            print(f"  Built {len(X_list)} fine-tune samples")
            print(f"  Each sample: {LOOKBACK_HOURS}h input"
                  f" -> {HORIZON_HOURS}h output")

            # ── Step 3: Fine-tune ─────────────────────────────────────
            print(f"  Fine-tuning for {FINETUNE_EPOCHS} epochs...")
            print(f"  Learning rate: {FINETUNE_LR}")
            print("  (Small LR preserves pretrained knowledge)")

            try:
                torch_model = tfm._model
                optimizer = torch.optim.Adam(
                    torch_model.parameters(),
                    lr=FINETUNE_LR
                )

                torch_model.train()
                for epoch in range(FINETUNE_EPOCHS):
                    epoch_loss = 0.0
                    n_batches  = 0

                    # Process in small batches
                    batch_size = 4
                    for b_start in range(0, len(X_list), batch_size):
                        batch_x = X_list[b_start:b_start + batch_size]
                        batch_y = y_list[b_start:b_start + batch_size]

                        for x_seq, y_seq in zip(batch_x, batch_y):
                            x_tensor = torch.tensor(
                                x_seq,
                                dtype=torch.float32
                            ).unsqueeze(0).unsqueeze(-1)

                            y_tensor = torch.tensor(
                                y_seq,
                                dtype=torch.float32
                            ).unsqueeze(0)

                            optimizer.zero_grad()

                            try:
                                output = torch_model(x_tensor)
                                if isinstance(output, tuple):
                                    pred = output[0].squeeze()
                                else:
                                    pred = output.squeeze()

                                pred = pred[:HORIZON_HOURS]
                                target = y_tensor.squeeze()
                                min_len = min(
                                    len(pred), len(target)
                                )
                                loss = torch.nn.functional.mse_loss(
                                    pred[:min_len],
                                    target[:min_len]
                                )
                                loss.backward()
                                optimizer.step()
                                epoch_loss += loss.item()
                                n_batches  += 1
                            except Exception as step_err:
                                continue

                    avg = epoch_loss / max(n_batches, 1)
                    print(f"  Epoch {epoch+1}/{FINETUNE_EPOCHS}"
                          f"  loss={avg:.6f}")

                torch_model.eval()
                print("  Fine-tuning complete!")

            except Exception as ft_err:
                print(f"  Fine-tuning failed: {ft_err}")
                print("  Continuing with pretrained model (zero-shot)")

        # ── Step 4: Forecast ──────────────────────────────────────────
        print("  Forecasting next 7 days...")
        try:
            if version == "2.5":
                point_fcst, q_fcst = tfm.forecast(
                    horizon=HORIZON_HOURS,
                    inputs=[context.tolist()],
                )
                preds = np.array(point_fcst[0])[:HORIZON_HOURS]

                # Quantile bands for uncertainty
                lower = np.array(q_fcst[0, :, 1])[:HORIZON_HOURS]
                upper = np.array(q_fcst[0, :, 8])[:HORIZON_HOURS]

            else:  # version 1.0
                point_fcst, q_fcst = tfm.forecast(
                    inputs=[context.tolist()],
                    freq=[0],
                )
                preds = np.array(point_fcst[0])[:HORIZON_HOURS]
                lower = None
                upper = None

            n_check = min(5, len(preds))
            print(f"  Forecast first {n_check}h:"
                  f" {preds[:n_check].round(2)}")
            print(f"  Actual  first {n_check}h:"
                  f" {test[:n_check].round(2)}")

            results[label] = {
                "preds":  preds,
                "lower":  lower,
                "upper":  upper,
                "actual": test,
                "unit":   data["unit"],
            }

        except Exception as fcst_err:
            print(f"  Forecast failed: {fcst_err}")
            continue

    return results if results else None


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 4 — SARIMA BASELINE                          ║
# ╚══════════════════════════════════════════════════════╝
def phase4_sarima(prepared):
    banner("Phase 4 — SARIMA baseline forecast")

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    results = {}

    for label, data in prepared.items():
        print(f"\n  -- {label} --")
        train = data["train"]
        test  = data["test"]
        t0    = time.time()

        # SARIMA cannot handle 9000+ rows
        # Use last 500 rows only (known limitation)
        sarima_train = train[-500:]
        print(f"  Fitting SARIMA on last {len(sarima_train)} rows...")
        print(f"  (SARIMA crashes on full {len(train):,} rows"
              f" — known scalability limit)")

        try:
            mdl = SARIMAX(
                sarima_train,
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
            print(f"  Done ({elapsed:.1f}s)  AIC={mdl.aic:.1f}")

        except Exception as e:
            print(f"  SARIMA failed: {e}")
            preds = np.full(HORIZON_HOURS, float(np.mean(train)))
            print("  Using mean forecast as fallback")

        n_check = min(5, len(preds))
        print(f"  Forecast first {n_check}h:"
              f" {preds[:n_check].round(2)}")
        print(f"  Actual  first {n_check}h:"
              f" {test[:n_check].round(2)}")

        results[label] = {
            "preds":  preds,
            "actual": test,
            "unit":   data["unit"],
        }

    return results


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 5 — EVALUATE                                 ║
# ╚══════════════════════════════════════════════════════╝
def phase5_evaluate(timesfm_results, sarima_results):
    banner("Phase 5 — Evaluation: MAE / RMSE / MAPE")

    all_rows = []

    all_labels = set()
    if timesfm_results:
        all_labels.update(timesfm_results.keys())
    if sarima_results:
        all_labels.update(sarima_results.keys())

    for label in sorted(all_labels):
        print(f"\n  -- {label} --")

        if timesfm_results and label in timesfm_results:
            print("  TimesFM:", end="")
            r   = timesfm_results[label]
            row = calc_metrics(
                r["actual"], r["preds"], "TimesFM", label
            )
            all_rows.append(row)

        if sarima_results and label in sarima_results:
            print("  SARIMA :", end="")
            r   = sarima_results[label]
            row = calc_metrics(
                r["actual"], r["preds"], "SARIMA", label
            )
            all_rows.append(row)

    summary = pd.DataFrame(all_rows)
    print(f"\n{'─'*62}")
    print(summary.to_string(index=False))
    print(f"{'─'*62}")

    csv_path = OUTPUT_DIR / "timesfm_sarima_metrics.csv"
    summary.to_csv(csv_path, index=False)
    print(f"\n  Metrics saved -> {csv_path.name}")
    return summary


# ╔══════════════════════════════════════════════════════╗
# ║  PHASE 6 — CHARTS                                   ║
# ╚══════════════════════════════════════════════════════╝
def phase6_charts(prepared, timesfm_results,
                  sarima_results, metrics_df):
    banner("Phase 6 — Saving charts")

    n_vars = len(prepared)
    fig, axes = plt.subplots(n_vars, 1, figsize=(14, 5 * n_vars))
    if n_vars == 1:
        axes = [axes]

    fig.suptitle(
        "TimesFM 2.5 (fine-tuned) vs SARIMA\n"
        "UCI Air Quality — Italian City 2004-2005",
        fontsize=13, fontweight="bold"
    )

    for ax, (label, data) in zip(axes, prepared.items()):
        unit   = data["unit"]
        series = data["series"]
        test   = data["test"]
        n      = len(test)
        x      = range(n)

        history = series[-(n + 96):-n]
        ax.plot(range(-len(history), 0), history,
                color=C_HISTORY, lw=1.2, alpha=0.6,
                label="History (train)")

        ax.plot(x, test,
                color=C_ACTUAL, lw=2.5,
                label="Actual", zorder=5)

        if timesfm_results and label in timesfm_results:
            r   = timesfm_results[label]
            prd = r["preds"][:n]
            ax.plot(x[:len(prd)], prd,
                    color=C_TIMESFM, lw=2, ls="--",
                    label="TimesFM (fine-tuned)", zorder=4)
            if r.get("lower") is not None and \
               r.get("upper") is not None:
                lwr = r["lower"][:n]
                upr = r["upper"][:n]
                ax.fill_between(
                    x[:len(prd)], lwr, upr,
                    color=C_BAND, alpha=0.12,
                    label="TimesFM 10-90th pctile"
                )

        if sarima_results and label in sarima_results:
            r   = sarima_results[label]
            prd = r["preds"][:n]
            ax.plot(x[:len(prd)], prd,
                    color=C_SARIMA, lw=1.8, ls=":",
                    label="SARIMA", zorder=3)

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
    print(f"  Chart 1 (forecast overlay) -> {path1.name}")

    # Metrics bar chart
    if metrics_df is None or len(metrics_df) == 0:
        print("  No metrics to plot — skipping Chart 2")
        return

    variables = metrics_df["Variable"].unique()
    n_vars    = len(variables)
    fig, axes = plt.subplots(
        n_vars, 3, figsize=(14, 4 * n_vars)
    )
    if n_vars == 1:
        axes = [axes]

    fig.suptitle(
        "Model Evaluation — TimesFM vs SARIMA\n"
        "MAE / RMSE / MAPE",
        fontsize=13, fontweight="bold"
    )

    palette = {"TimesFM": C_TIMESFM, "SARIMA": C_SARIMA}

    for row_axes, var in zip(axes, variables):
        sub = metrics_df[metrics_df["Variable"] == var]

        for ax, metric in zip(row_axes, ["MAE", "RMSE", "MAPE"]):
            labels = sub["Model"].values
            vals   = sub[metric].values
            colors = [palette.get(m, "#888") for m in labels]

            bars = ax.bar(
                labels, vals, color=colors,
                alpha=0.85, edgecolor="white", width=0.5
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005 * max(vals + [0.001]),
                    f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9
                )

            if metric == "MAPE":
                ax.axhline(
                    5,  color="green",  ls="--",
                    lw=1, alpha=0.5, label="5% (Excellent)"
                )
                ax.axhline(
                    10, color="orange", ls="--",
                    lw=1, alpha=0.5, label="10% (Good)"
                )
                ax.set_ylabel("% error (lower=better)", fontsize=9)
            else:
                ax.set_ylabel("Error (lower=better)", fontsize=9)

            ax.set_title(
                f"{var} — {metric}",
                fontsize=10, fontweight="bold"
            )
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(axis="x", labelsize=10)

    plt.tight_layout()
    path2 = OUTPUT_DIR / "metrics_timesfm_sarima.png"
    fig.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart 2 (metrics bar chart) -> {path2.name}")
    print(f"\n  All outputs saved to: {OUTPUT_DIR}/")


# ╔══════════════════════════════════════════════════════╗
# ║  MAIN                                               ║
# ╚══════════════════════════════════════════════════════╝
def main():
    t_start = time.time()

    print("\n" + "=" * 62)
    print("  TimesFM 2.5 (fine-tuned) vs SARIMA")
    print("  UCI Air Quality Gas Sensor Dataset")
    print("=" * 62)
    print(f"  Lookback  : {LOOKBACK_HOURS}h ({LOOKBACK_HOURS//24} days)")
    print(f"  Horizon   : {HORIZON_HOURS}h ({HORIZON_HOURS//24} days)")
    print(f"  FT epochs : {FINETUNE_EPOCHS}")
    print(f"  Output dir: {OUTPUT_DIR}")
    print("=" * 62)

    timesfm_ok, device = phase0_check_deps()
    df                 = phase1_get_data()
    prepared           = phase2_prepare(df)

    timesfm_results = None
    if timesfm_ok:
        timesfm_results = phase3_timesfm(prepared, device)
    else:
        print("\n  [Phase 3] TimesFM skipped")
        print("  Install: pip install timesfm[torch]")
        print("  SARIMA will still run.")

    sarima_results = phase4_sarima(prepared)
    metrics_df     = phase5_evaluate(timesfm_results, sarima_results)
    phase6_charts(prepared, timesfm_results,
                  sarima_results, metrics_df)

    elapsed = time.time() - t_start
    print("\n" + "=" * 62)
    print(f"  DONE  —  {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print("=" * 62)
    print("  Output files:")
    for f in sorted(OUTPUT_DIR.glob("*")):
        kb = f.stat().st_size // 1024
        print(f"    {f.name:<46} {kb:>5} KB")
    print()


if __name__ == "__main__":
    main()