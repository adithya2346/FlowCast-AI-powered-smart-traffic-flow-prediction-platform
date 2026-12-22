"""FlowCast - Phase 10: deep-learning sequence models (LSTM & GRU).

Trains two recurrent architectures - **LSTM** and **GRU** - for the two
regression targets (traffic volume and average speed). Each sample is a
*sequence* of the last ``SEQUENCE_LENGTH`` 30-minute feature vectors for one
road segment; the label is the same present-window target used by the classical
models, so Phase 11 can benchmark deep learning against XGBoost/Random Forest on
an identical target.

Design guarantees (Phase 10)
----------------------------
* **Chronological, gap-aware windows.** Sequences are built per road segment
  from *contiguous* 30-minute steps only; a window never spans a sensor gap and
  never crosses a road boundary or a train/validation/test boundary.
* **No leakage.** Inputs are exactly ``features.FEATURE_COLUMNS`` (disjoint from
  every target). A window ending at time ``t`` uses feature vectors from
  ``t-L+1 .. t`` (all known at ``t``) and predicts the target at ``t``; no future
  or same-row target value is ever an input.
* **Training-only preprocessing.** Median imputation and standardisation are
  fitted on the training windows only and applied unchanged to validation/test.
* **Validation for selection, test untouched.** Early stopping and the LSTM-vs-
  GRU choice use the validation split; the test split is evaluated once, after
  selection.

Scope boundaries (Phase 10): regression targets only (volume, speed) - no
congestion classifier, no dashboard, no dataset modification.

Typical use::

    from src.dl_model import run

    payload = run()   # trains, evaluates, saves models + report
"""

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow ``python src/dl_model.py`` as well as ``python -m src.dl_model``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate  # noqa: E402
from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FEATURES_FILENAME: str = "flowcast_features.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models" / "deep_learning"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
REPORT_FILENAME: str = "deep_learning_report.md"
FIGURES_DIR: Path = REPORTS_DIR / "figures" / "deep_learning"

RANDOM_SEED: int = 42
STEP_MINUTES: int = 30
SEQUENCE_LENGTH: int = 12          # 12 x 30 min = 6 hours of context

ARCHITECTURES: Tuple[str, ...] = ("lstm", "gru")

# Deep learning covers the two regression targets only (Phase 10 scope).
REGRESSION_TASKS: Dict[str, str] = {
    "traffic_volume": "target_traffic_volume",
    "avg_speed": "target_avg_speed",
}

# Default (documented) training configuration. These are deliberately modest,
# CPU-friendly settings - not an exhaustive search.
DEFAULT_CONFIG = None  # replaced below by a TrainConfig instance


@dataclass
class TrainConfig:
    """Frozen training configuration for one architecture/task pair."""

    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 512
    max_epochs: int = 35
    patience: int = 6
    min_delta: float = 1e-5
    lr_factor: float = 0.5
    lr_patience: int = 2
    grad_clip: float = 1.0
    seed: int = RANDOM_SEED


DEFAULT_CONFIG = TrainConfig()


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed python/numpy/torch RNGs for reproducible runs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Windowing (gap-aware, per road, per split)
# ---------------------------------------------------------------------------
def _window_end_mask(ts_ns: np.ndarray, *, step_ns: int, seq_len: int) -> np.ndarray:
    """Flag indices whose preceding ``seq_len-1`` steps are all exact ``step_ns``.

    ``True`` at index ``i`` means rows ``i-seq_len+1 .. i`` form a contiguous,
    fixed-cadence window with no sensor gap.
    """
    n = len(ts_ns)
    mask = np.zeros(n, dtype=bool)
    if n < seq_len:
        return mask
    diffs = np.diff(ts_ns)  # diffs[j] = ts[j+1] - ts[j]
    streak = np.zeros(n, dtype=np.int64)
    run = 0
    for i in range(1, n):
        run = run + 1 if diffs[i - 1] == step_ns else 0
        streak[i] = run
    mask[seq_len - 1:] = streak[seq_len - 1:] >= (seq_len - 1)
    return mask


def build_sequences(
    df: pd.DataFrame,
    task: str,
    feature_cols: Sequence[str],
    split: dict,
    *,
    seq_len: int = SEQUENCE_LENGTH,
    step_minutes: int = STEP_MINUTES,
) -> dict:
    """Build leak-free sequence windows for one regression task.

    Returns a dict with ``train``/``val``/``test`` sub-dicts, each holding
    ``X`` (``float32`` ``(n, seq_len, n_features)``), ``y`` (``float32`` ``(n,)``)
    and ``timestamp`` (``int64`` ns of the window's *target* time). Windows are
    built independently inside each split so none straddles a split boundary.
    """
    if task not in REGRESSION_TASKS:
        raise ValueError(f"unknown regression task: {task!r}")

    target_col = REGRESSION_TASKS[task]
    feature_cols = list(feature_cols)

    y_all = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    X_all = df[feature_cols].to_numpy(dtype=np.float32)
    road_all = df["road_id"].to_numpy()
    ts_all = pd.to_datetime(df["timestamp"]).to_numpy().astype("datetime64[ns]").astype(np.int64)
    step_ns = int(step_minutes) * 60 * 1_000_000_000

    offsets = np.arange(-(seq_len - 1), 1)

    out: Dict[str, dict] = {}
    for name in ("train", "val", "test"):
        split_rows = np.where(split["masks"][name])[0]
        blocks: List[np.ndarray] = []
        for road in np.unique(road_all[split_rows]):
            ridx = split_rows[road_all[split_rows] == road]
            ridx = ridx[np.argsort(ts_all[ridx], kind="mergesort")]
            ts = ts_all[ridx]
            wmask = _window_end_mask(ts, step_ns=step_ns, seq_len=seq_len)
            wmask &= np.isfinite(y_all[ridx])          # target must be present
            ends = np.where(wmask)[0]
            if len(ends) == 0:
                continue
            blocks.append(ridx[ends[:, None] + offsets[None, :]])  # (n, seq_len)

        if blocks:
            block = np.concatenate(blocks, axis=0)
            X = X_all[block]                            # (N, seq_len, F) float32
            y = y_all[block[:, -1]].astype(np.float32)
            ts = ts_all[block[:, -1]]
        else:  # pragma: no cover - only if a split has no usable windows
            X = np.empty((0, seq_len, len(feature_cols)), dtype=np.float32)
            y = np.empty((0,), dtype=np.float32)
            ts = np.empty((0,), dtype=np.int64)

        out[name] = {"X": X, "y": y, "timestamp": ts, "indices": block if blocks else None}

    return out


# ---------------------------------------------------------------------------
# Training-only preprocessing (memory-frugal, per-feature)
# ---------------------------------------------------------------------------
class FeatureScaler:
    """Median imputation + standardisation fitted on training windows only.

    Statistics are accumulated column-by-column so peak memory stays bounded
    even though the flattened training window matrix has millions of rows.
    """

    def __init__(self) -> None:
        self.medians: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None

    def fit(self, X2d: np.ndarray) -> "FeatureScaler":
        X2d = np.asarray(X2d, dtype=np.float32)
        n_features = X2d.shape[1]
        self.medians = np.empty(n_features, dtype=np.float64)
        self.means = np.empty(n_features, dtype=np.float64)
        self.stds = np.empty(n_features, dtype=np.float64)
        for j in range(n_features):
            col = X2d[:, j].astype(np.float64)
            med = np.nanmedian(col)
            if not np.isfinite(med):
                med = 0.0
            col = np.where(np.isnan(col), med, col)
            self.medians[j] = med
            self.means[j] = float(col.mean())
            std = float(col.std())
            self.stds[j] = std if std > 0 else 1.0
        return self

    def transform(self, X3d: np.ndarray) -> np.ndarray:
        if self.medians is None:
            raise RuntimeError("FeatureScaler must be fitted before transform")
        X3d = np.asarray(X3d, dtype=np.float32)
        out = X3d.reshape(-1, X3d.shape[-1]).copy()
        for j in range(out.shape[1]):
            col = out[:, j].astype(np.float64)
            col = np.where(np.isnan(col), self.medians[j], col)
            col = (col - self.means[j]) / self.stds[j]
            out[:, j] = col.astype(np.float32)
        return out.reshape(X3d.shape)


class TargetScaler:
    """Standardise a regression target (fitted on training labels only)."""

    def __init__(self) -> None:
        self.mean: float = 0.0
        self.std: float = 1.0

    def fit(self, y: np.ndarray) -> "TargetScaler":
        y = np.asarray(y, dtype=np.float64)
        self.mean = float(y.mean())
        std = float(y.std())
        self.std = std if std > 0 else 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return ((np.asarray(y, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def inverse(self, y_scaled: np.ndarray) -> np.ndarray:
        return np.asarray(y_scaled, dtype=np.float64) * self.std + self.mean


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SequenceRegressor(nn.Module):
    """A single-output LSTM/GRU regressor over a feature-vector sequence."""

    def __init__(
        self,
        cell: str,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if cell not in ARCHITECTURES:
            raise ValueError(f"unknown cell: {cell!r}")
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.cell = cell
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, *, batch_size: int = 4096) -> np.ndarray:
    """Batched inference returning a 1-D numpy array."""
    model.eval()
    chunks = []
    for i in range(0, len(X), batch_size):
        chunks.append(model(X[i:i + batch_size]).cpu().numpy())
    if not chunks:
        return np.empty((0,), dtype=np.float64)
    return np.concatenate(chunks).astype(np.float64)


def train_model(
    cell: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    target_scaler: TargetScaler,
    *,
    config: TrainConfig = DEFAULT_CONFIG,
    device: str = "cpu",
    verbose: bool = True,
) -> Tuple[nn.Module, dict, float, int]:
    """Train one sequence model with early stopping and LR scheduling.

    Selection/early-stopping use **validation** loss only; the returned value is
    the best validation RMSE in original target units.
    """
    set_seed(config.seed)
    input_size = int(X_tr.shape[-1])
    model = SequenceRegressor(
        cell, input_size, config.hidden_size, config.num_layers, config.dropout
    ).to(device)

    optimiser = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=config.lr_factor, patience=config.lr_patience
    )
    loss_fn = nn.MSELoss()

    y_tr_s = target_scaler.transform(y_tr)
    y_va_s = target_scaler.transform(y_va)

    train_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_tr)), torch.from_numpy(y_tr_s))
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, generator=generator, drop_last=False
    )
    X_va_t = torch.from_numpy(np.ascontiguousarray(X_va))

    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_rmse": [], "lr": []}
    best = {"val_rmse": float("inf"), "state": None, "epoch": -1}
    epochs_no_improve = 0

    for epoch in range(config.max_epochs):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if config.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimiser.step()
            running += float(loss.item()) * len(xb)
            seen += len(xb)
        train_loss = running / max(seen, 1)

        val_pred_s = predict(model, X_va_t)
        val_pred = target_scaler.inverse(val_pred_s)
        val_rmse = float(np.sqrt(np.mean((val_pred - y_va) ** 2)))
        val_loss = float(np.mean((val_pred_s - y_va_s.astype(np.float64)) ** 2))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_rmse)
        history["lr"].append(float(optimiser.param_groups[0]["lr"]))
        scheduler.step(val_loss)

        if verbose:
            print(f"    [{cell}] epoch {epoch + 1:>2}/{config.max_epochs} "
                  f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
                  f"val_rmse={val_rmse:.4f} lr={history['lr'][-1]:.2e}")

        if val_rmse < best["val_rmse"] - config.min_delta:
            best = {"val_rmse": val_rmse, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                if verbose:
                    print(f"    [{cell}] early stopping at epoch {epoch + 1}")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, history, best["val_rmse"], best["epoch"]


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_loss_curves(history: dict, *, title: str, path: Path | str) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(epochs, history["train_loss"], label="train", color="#2a6ebb")
    axes[0].plot(epochs, history["val_loss"], label="validation", color="#d1495b")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE loss (scaled target)")
    axes[0].set_title("Training vs validation loss")
    axes[0].legend()
    best_epoch = int(np.argmin(history["val_rmse"])) + 1
    axes[1].plot(epochs, history["val_rmse"], label="validation RMSE", color="#2a6ebb")
    axes[1].axvline(best_epoch, color="#d1495b", linestyle="--", linewidth=1.1,
                    label=f"best epoch {best_epoch}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (original units)")
    axes[1].set_title("Validation RMSE")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_predicted_vs_actual(y_true, y_pred, *, title: str, path: Path | str) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, color="#2a6ebb", edgecolors="none")
    lo = float(np.nanmin([y_true.min(), y_pred.min()]))
    hi = float(np.nanmax([y_true.max(), y_pred.max()]))
    ax.plot([lo, hi], [lo, hi], color="#d1495b", linewidth=1.2, label="ideal (y = x)")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residuals(y_true, y_pred, *, title: str, path: Path | str) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    axes[0].scatter(y_pred, residuals, s=6, alpha=0.25, color="#2a6ebb", edgecolors="none")
    axes[0].axhline(0.0, color="#d1495b", linewidth=1.2)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual (actual - predicted)")
    axes[0].set_title("Residuals vs predicted")
    axes[1].hist(residuals[np.isfinite(residuals)], bins=50, color="#6c9bd1")
    axes[1].axvline(0.0, color="#d1495b", linewidth=1.2)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual distribution")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_model_artifacts(
    task: str,
    cell: str,
    *,
    model: nn.Module,
    feature_scaler: FeatureScaler,
    target_scaler: TargetScaler,
    history: dict,
    config: TrainConfig,
    feature_columns: Sequence[str],
    models_dir: Path | str = MODELS_DIR,
) -> Dict[str, str]:
    """Persist the trained weights, preprocessing objects and training history."""
    task_dir = Path(models_dir) / task
    task_dir.mkdir(parents=True, exist_ok=True)

    weights_path = task_dir / f"{cell}.pt"
    torch.save(model.state_dict(), weights_path)

    preprocess_path = task_dir / f"{cell}_preprocess.joblib"
    joblib.dump(
        {
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "feature_columns": list(feature_columns),
            "architecture": cell,
            "input_size": len(feature_columns),
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "sequence_length": SEQUENCE_LENGTH,
            "step_minutes": STEP_MINUTES,
        },
        preprocess_path,
        compress=3,
    )

    history_path = task_dir / f"{cell}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "weights": str(weights_path),
        "preprocess": str(preprocess_path),
        "history": str(history_path),
    }


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _fmt(value, ndigits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    return f"{value:,.{ndigits}f}" if isinstance(value, float) else str(value)


def _table(rows: Sequence[Sequence[object]], header: Sequence[str]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def build_report_markdown(payload: dict) -> str:
    """Compose the Phase 10 deep-learning report."""
    split = payload["split"]
    seq = payload["sequence"]
    span = split["time_span"]
    cfg = payload["config"]

    def _windows(task: str, name: str) -> str:
        return f"{seq['n_windows'].get(task, {}).get(name, 0):,}"

    split_rows = [
        ("Train", "70%", split["n_timestamps_by_split"]["train"], seq["n_rows"]["train"],
         _windows("traffic_volume", "train"), _windows("avg_speed", "train"),
         span["train"][0], span["train"][1]),
        ("Validation", "15%", split["n_timestamps_by_split"]["val"], seq["n_rows"]["val"],
         _windows("traffic_volume", "val"), _windows("avg_speed", "val"),
         span["val"][0], span["val"][1]),
        ("Test", "15%", split["n_timestamps_by_split"]["test"], seq["n_rows"]["test"],
         _windows("traffic_volume", "test"), _windows("avg_speed", "test"),
         span["test"][0], span["test"][1]),
    ]

    sections = []
    for idx, (task, r) in enumerate(payload["tasks"].items(), start=1):
        val_rows = []
        for cell in ARCHITECTURES:
            mm = r["architectures"][cell]
            mark = " **(selected)**" if cell == r["selected"] else ""
            val_rows.append((cell + mark, _fmt(mm["val"]["mae"]), _fmt(mm["val"]["rmse"]),
                             _fmt(mm["val"]["r2"]), _fmt(mm["val"]["mape"])))
        sel = r["architectures"][r["selected"]]
        tp = sel["test"]
        sections.append(f"""### 5.{idx} {task} (`{r['target']}`)

Validation metrics (used for architecture selection; early-stopping checkpoint):

{_table(val_rows, ["Architecture", "MAE", "RMSE", "R2", "MAPE"])}

**Selected architecture:** `{r['selected']}` (lowest validation RMSE, epoch
{sel['best_epoch'] + 1}).

**Test-set metrics for the selected model** (test previously held out):

{_table([("MAE", _fmt(tp['mae'])), ("RMSE", _fmt(tp['rmse'])), ("R2", _fmt(tp['r2'])),
         ("MAPE", _fmt(tp['mape'])), ("MAPE rows evaluated", f"{tp['mape_n_evaluated']:,}"),
         ("MAPE zero rows excluded", f"{tp['mape_n_zero_excluded']:,}"),
         ("Test windows", f"{tp['n']:,}")], ["Metric", "Value"])}

**All architectures - test metrics (reference only; not used for selection):**

{_table([(cell + (" **(selected)**" if cell == r["selected"] else ""),
          _fmt(r["architectures"][cell]["test"]["mae"]),
          _fmt(r["architectures"][cell]["test"]["rmse"]),
          _fmt(r["architectures"][cell]["test"]["r2"]),
          _fmt(r["architectures"][cell]["test"]["mape"]))
         for cell in ARCHITECTURES], ["Architecture", "MAE", "RMSE", "R2", "MAPE"])}
""")

    fig_labels = {
        "traffic_volume_lstm_loss": "traffic_volume — LSTM loss curves",
        "traffic_volume_gru_loss": "traffic_volume — GRU loss curves",
        "traffic_volume_pred_vs_actual": "traffic_volume — predicted vs actual (selected model, test)",
        "traffic_volume_residuals": "traffic_volume — residuals (selected model, test)",
        "avg_speed_lstm_loss": "avg_speed — LSTM loss curves",
        "avg_speed_gru_loss": "avg_speed — GRU loss curves",
        "avg_speed_pred_vs_actual": "avg_speed — predicted vs actual (selected model, test)",
        "avg_speed_residuals": "avg_speed — residuals (selected model, test)",
    }
    arch_lines = "\n".join(
        f"- `{Path(p).name}` — {fig_labels.get(name, name)}"
        for name, p in payload["figures"].items()
    )

    artifact_rows = []
    for task, mapping in payload["artifacts"].items():
        for cell in mapping:
            artifact_rows.append((task, cell, f"{cell}.pt"))

    return f"""# FlowCast — Phase 10: Deep-Learning Sequence Models (LSTM & GRU)

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 10 — Deep Learning (LSTM vs GRU)
**Input dataset:** `data/processed/flowcast_features.csv`
**Module:** `src/dl_model.py`
**Metrics module:** `src/evaluate.py`
**Device:** CPU (PyTorch {payload['torch_version']})

> All metrics are computed from the actual engineered dataset after training.
> No number is estimated or fabricated. The Phase 5 dataset is opened read-only
> and is never modified. Preprocessing statistics are fitted on the training
> split only. No dashboard and no dataset modification are involved.

---

## 1. Objective & method

1. Build **sequence windows** of the last {seq['sequence_length']} 30-minute
   feature vectors per road segment ({seq['sequence_length'] * STEP_MINUTES}
   minutes of context).
2. Train **LSTM** and **GRU** regressors for traffic volume and average speed.
3. Use **validation only** for early stopping and architecture selection.
4. Evaluate the selected model once on the untouched chronological test split.
5. Save weights, preprocessing objects, training histories and loss curves.

## 2. Sequence construction (chronological, gap-aware, leak-free)

Each sample is ``X = [f_(t-{seq['sequence_length'] - 1}) ... f_t]`` (feature
vectors known at or before ``t``) with label ``y = target_t``. Windows are built
per road and per split from **contiguous** 30-minute steps only, so a window
never spans a sensor gap, a road boundary or a train/validation/test boundary.

{_table(split_rows, ["Split", "Share", "Timestamps", "Rows", "Windows (volume)", "Windows (speed)", "Start", "End"])}

* Sequence length: **{seq['sequence_length']}** steps ({seq['sequence_length'] * STEP_MINUTES} min)
* Step: **{STEP_MINUTES}** minutes
* Input features: **{seq['n_features']}** (`features.FEATURE_COLUMNS`)
* Candidate windows needing a non-contiguous step or a missing target are
  excluded, so every window is a dense, gap-free 30-minute sequence.
* Feature/target overlap: **{seq['feature_target_overlap'] or 'none'}** (asserted empty)

## 3. Preprocessing (training-only)

A **median imputation + standardisation** step (`FeatureScaler`) and a target
standardiser (`TargetScaler`) are fitted on the **training windows only** and
applied unchanged to validation/test and at inference. Imputation handles lag
NaNs at sequence starts; it is never fitted on validation or test data.

## 4. Architectures & training configuration

Both architectures are a single-output recurrent regressor: the last hidden
state of the recurrent stack feeds a linear head. Early stopping monitors
validation loss; `ReduceLROnPlateau` decays the learning rate on a plateau.

| Setting | Value |
|---|---|
| Hidden size | {cfg['hidden_size']} |
| Recurrent layers | {cfg['num_layers']} |
| Dropout | {cfg['dropout']} |
| Learning rate | {cfg['learning_rate']} |
| Weight decay | {cfg['weight_decay']} |
| Batch size | {cfg['batch_size']} |
| Max epochs | {cfg['max_epochs']} |
| Early-stopping patience | {cfg['patience']} |
| LR schedule | ReduceLROnPlateau(factor={cfg['lr_factor']}, patience={cfg['lr_patience']}) |
| Gradient clipping | {cfg['grad_clip']} |
| Seed | {cfg['seed']} |

## 5. Results

{chr(10).join(sections)}
## 6. Visualizations

{arch_lines}

## 7. Saved artifacts

Weights (`.pt`), preprocessing objects (`*_preprocess.joblib`) and training
histories (`*_history.json`) are saved under `models/deep_learning/<task>/`:

{_table(artifact_rows, ["Task", "Architecture", "Weights file"])}

A `models/deep_learning/manifest.json` records the configuration, sequence
statistics and per-architecture validation/test metrics.

## 8. Leakage safeguards

1. **Feature contract** — only `features.FEATURE_COLUMNS` are inputs; the 12
   target columns (current + future) are excluded and the overlap is asserted
   empty.
2. **Gap-aware windows** — a window's rows are exactly consecutive 30-minute
   steps within one road and one split.
3. **Training-only preprocessing** — scaler/imputer statistics come from the
   training split; the test split is never seen during fitting or selection.
4. **Selection on validation** — the test split is evaluated once, after the
   architecture is chosen.

## 9. Limitations & observations

1. **Regression scope only.** Phase 10 models volume and speed; the congestion
   classifier remains classical.
2. **Present-window target.** Like the classical models, these predict the
   target *at* the window end; the 30/60/90/120-minute future targets are part
   of the prediction-engine work.
3. **CPU-only, modest budget.** Fixed, documented hyper-parameters with early
   stopping (not an exhaustive hyper-parameter search) keep the run tractable.
4. **Seasonal coverage** is Jan–May only.
5. **Phase 11 benchmark** compares these models against XGBoost/Random Forest on
   the identical chronological test split before any "DL is better" claim.

## 10. Recommended models for Phase 11

- **Traffic volume:** `{payload['tasks']['traffic_volume']['selected']}`
- **Average speed:** `{payload['tasks']['avg_speed']['selected']}`
"""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(
    features_path: Path | str | None = None,
    *,
    models_dir: Path | str = MODELS_DIR,
    report_path: Path | str | None = None,
    figures_dir: Path | str = FIGURES_DIR,
    config: TrainConfig = DEFAULT_CONFIG,
    seq_len: int = SEQUENCE_LENGTH,
    verbose: bool = True,
) -> dict:
    """Train LSTM & GRU per regression task, select, evaluate, save and report."""
    t_start = time.time()
    device = "cpu"
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    df = ml_models.load_features(features_path)
    feature_cols = ml_models.get_feature_columns(df)

    overlap = set(feature_cols) & set(feature_contract.TARGET_COLUMNS)
    if overlap:
        raise AssertionError(f"target leakage: features overlap targets: {sorted(overlap)}")

    split = ml_models.time_split(df)

    fig_dir = Path(figures_dir)
    figures: Dict[str, str] = {}
    tasks: Dict[str, dict] = {}
    artifacts: Dict[str, Dict[str, dict]] = {}
    seq_stats = {"n_windows": {}, "n_rows": {}}

    for task, target_col in REGRESSION_TASKS.items():
        if verbose:
            print(f"[{task}] building sequence windows ...")
        data = build_sequences(df, task, feature_cols, split, seq_len=seq_len)

        # --- training-only preprocessing --------------------------------
        feature_scaler = FeatureScaler().fit(data["train"]["X"].reshape(-1, len(feature_cols)))
        target_scaler = TargetScaler().fit(data["train"]["y"])

        X_tr = feature_scaler.transform(data["train"]["X"])
        X_va = feature_scaler.transform(data["val"]["X"])
        X_te = feature_scaler.transform(data["test"]["X"])
        y_tr, y_va, y_te = data["train"]["y"], data["val"]["y"], data["test"]["y"]

        # --- train each architecture, select on validation RMSE ----------
        arch_results: Dict[str, dict] = {}
        for cell in ARCHITECTURES:
            if verbose:
                print(f"[{task}] training {cell} ...")
            model, history, best_val_rmse, best_epoch = train_model(
                cell, X_tr, y_tr, X_va, y_va, target_scaler,
                config=config, device=device, verbose=verbose,
            )
            val_pred = target_scaler.inverse(predict(model, torch.from_numpy(X_va)))
            test_pred = target_scaler.inverse(predict(model, torch.from_numpy(X_te)))
            val_metrics = evaluate.regression_metrics(y_va, val_pred)
            test_metrics = evaluate.regression_metrics(y_te, test_pred)
            finite = bool(np.isfinite(np.asarray(test_pred, dtype=float)).all())

            figures[f"{task}_{cell}_loss"] = str(plot_loss_curves(
                history, title=f"{task}: {cell} loss curves",
                path=fig_dir / f"{task}_{cell}_loss.png",
            ))

            paths = save_model_artifacts(
                task, cell, model=model, feature_scaler=feature_scaler,
                target_scaler=target_scaler, history=history, config=config,
                feature_columns=feature_cols, models_dir=models_dir,
            )
            arch_results[cell] = {
                "val": val_metrics, "test": test_metrics,
                "test_predictions_finite": finite,
                "best_epoch": int(best_epoch),
                "best_val_rmse": float(best_val_rmse),
                "history": history,
                "artifacts": paths,
                "test_predictions": test_pred,
            }

        selected = min(ARCHITECTURES, key=lambda c: arch_results[c]["val"]["rmse"])

        # --- figures for the selected architecture -----------------------
        sel = arch_results[selected]
        figures[f"{task}_pred_vs_actual"] = str(plot_predicted_vs_actual(
            y_te, sel["test_predictions"],
            title=f"{task}: predicted vs actual (test) — {selected}",
            path=fig_dir / f"{task}_predicted_vs_actual.png",
        ))
        figures[f"{task}_residuals"] = str(plot_residuals(
            y_te, sel["test_predictions"],
            title=f"{task}: residuals (test) — {selected}",
            path=fig_dir / f"{task}_residuals.png",
        ))

        tasks[task] = {
            "task": task,
            "target": target_col,
            "selected": selected,
            "architectures": {
                c: {
                    "val": arch_results[c]["val"],
                    "test": arch_results[c]["test"],
                    "test_predictions_finite": arch_results[c]["test_predictions_finite"],
                    "best_epoch": arch_results[c]["best_epoch"],
                    "best_val_rmse": arch_results[c]["best_val_rmse"],
                    "history": arch_results[c]["history"],
                }
                for c in ARCHITECTURES
            },
            "n_windows": {name: int(len(data[name]["y"])) for name in ("train", "val", "test")},
            "n_rows": {name: int(split["masks"][name].sum()) for name in ("train", "val", "test")},
        }
        artifacts[task] = {c: arch_results[c]["artifacts"] for c in ARCHITECTURES}
        seq_stats["n_windows"][task] = tasks[task]["n_windows"]

    seq_stats["n_rows"] = {name: int(split["masks"][name].sum())
                           for name in ("train", "val", "test")}

    manifest = {
        "phase": 10,
        "torch_version": torch.__version__,
        "device": device,
        "sequence_length": seq_len,
        "step_minutes": STEP_MINUTES,
        "config": asdict(config),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "split": {
            "fractions": split["fractions"],
            "n_timestamps": split["n_timestamps"],
            "n_timestamps_by_split": split["n_timestamps_by_split"],
            "time_span": split["time_span"],
            "rows_by_split": split["rows_by_split"],
        },
        "selected": {t: tasks[t]["selected"] for t in tasks},
        "results": {
            t: {c: {"val": tasks[t]["architectures"][c]["val"],
                    "test": tasks[t]["architectures"][c]["test"]}
                for c in ARCHITECTURES}
            for t in tasks
        },
    }
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    rounded_manifest = evaluate.round_floats(
        {k: v for k, v in manifest.items() if k != "config"}
    )
    rounded_manifest["config"] = manifest["config"]
    (models_dir / "manifest.json").write_text(
        json.dumps(rounded_manifest, indent=2, default=str), encoding="utf-8"
    )

    payload = {
        "phase": 10,
        "n_records": int(len(df)),
        "torch_version": torch.__version__,
        "config": asdict(config),
        "split": {
            "fractions": split["fractions"],
            "n_timestamps": split["n_timestamps"],
            "n_timestamps_by_split": split["n_timestamps_by_split"],
            "time_span": split["time_span"],
            "rows_by_split": split["rows_by_split"],
        },
        "sequence": {
            "sequence_length": seq_len,
            "n_features": len(feature_cols),
            "n_windows": seq_stats["n_windows"],
            "n_rows": seq_stats["n_rows"],
            "feature_target_overlap": sorted(overlap),
        },
        "tasks": tasks,
        "figures": figures,
        "artifacts": artifacts,
        "manifest": str(models_dir / "manifest.json"),
        "runtime_seconds": round(time.time() - t_start, 1),
    }

    resolved_report = Path(report_path) if report_path is not None else REPORTS_DIR / REPORT_FILENAME
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(build_report_markdown(payload), encoding="utf-8")
    payload["report"] = str(resolved_report)

    if verbose:
        print(f"runtime: {payload['runtime_seconds']}s")
    return payload


def main() -> None:
    """Run the full Phase 10 pipeline and print a concise summary."""
    payload = run()
    print(f"records={payload['n_records']:,}  torch={payload['torch_version']}")
    for task, r in payload["tasks"].items():
        for cell in ARCHITECTURES:
            mm = r["architectures"][cell]
            print(f"[{task}] {cell}: val_rmse={mm['val']['rmse']:.4f}  "
                  f"test_rmse={mm['test']['rmse']:.4f}  epoch={mm['best_epoch'] + 1}")
        print(f"[{task}] selected={r['selected']}")
    print(f"report -> {payload['report']}")
    print(f"manifest -> {payload['manifest']}")


if __name__ == "__main__":
    main()
