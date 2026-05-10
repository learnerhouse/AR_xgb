import os
import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_xgb_multitask")
DATA_PATH = os.path.join(CACHE_DIR, "data.csv")
SPLIT_PATH = os.path.join(CACHE_DIR, "split.json")

SEED = 42
TIME_BUDGET = 300

N_SAMPLES = 50_000
N_FEATURES = 32
TASKS = ("task_a", "task_b", "task_c")
VAL_FRACTION = 0.2
TRAIN_UNLABELED_FRACTION = 0.7


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def _make_splits(n_samples, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_samples, dtype=np.int64)
    rng.shuffle(idx)
    n_val = int(round(n_samples * VAL_FRACTION))
    val_idx = np.sort(idx[:n_val])
    train_idx = np.sort(idx[n_val:])
    return train_idx, val_idx


def _write_split(train_idx, val_idx):
    payload = {
        "seed": SEED,
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "tasks": list(TASKS),
        "n_features": N_FEATURES,
    }
    with open(SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def _read_split():
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return (
        np.array(payload["train_idx"], dtype=np.int64),
        np.array(payload["val_idx"], dtype=np.int64),
    )


def _generate_synthetic_dataset():
    _ensure_cache_dir()
    rng = np.random.default_rng(SEED)

    X = rng.standard_normal(size=(N_SAMPLES, N_FEATURES), dtype=np.float32)
    W = rng.standard_normal(size=(N_FEATURES, len(TASKS)), dtype=np.float32)
    b = rng.standard_normal(size=(len(TASKS),), dtype=np.float32) * 0.2
    logits = (
        X.astype(np.float64) @ W.astype(np.float64)
        + b.astype(np.float64)
        + 0.3 * rng.standard_normal(size=(N_SAMPLES, len(TASKS))).astype(np.float64)
    )
    probs = _sigmoid(logits).astype(np.float32)
    Y = (probs >= 0.5).astype(np.float32)

    train_idx, val_idx = _make_splits(N_SAMPLES, seed=SEED)

    Y_train = Y[train_idx].copy()
    mask = rng.random(size=Y_train.shape, dtype=np.float32) < TRAIN_UNLABELED_FRACTION
    Y_train[mask] = np.nan

    Y_masked = Y.copy()
    Y_masked[train_idx] = Y_train
    Y_masked[val_idx] = Y[val_idx]

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES)])
    for j, t in enumerate(TASKS):
        df[t] = Y_masked[:, j]

    df.to_csv(DATA_PATH, index=False)
    _write_split(train_idx, val_idx)


def ensure_data():
    _ensure_cache_dir()
    if os.path.exists(DATA_PATH) and os.path.exists(SPLIT_PATH):
        return
    _generate_synthetic_dataset()


@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    feature_names: tuple[str, ...]
    task_names: tuple[str, ...]


def load_dataset():
    ensure_data()
    df = pd.read_csv(DATA_PATH)
    feature_names = tuple(f"f{i}" for i in range(N_FEATURES))
    X = df.loc[:, list(feature_names)].to_numpy(dtype=np.float32, copy=True)
    Y = df.loc[:, list(TASKS)].to_numpy(dtype=np.float32, copy=True)
    train_idx, val_idx = _read_split()
    if not np.isfinite(X).all() or not np.isfinite(Y[val_idx]).all() or np.isnan(Y[val_idx]).any():
        _generate_synthetic_dataset()
        df = pd.read_csv(DATA_PATH)
        X = df.loc[:, list(feature_names)].to_numpy(dtype=np.float32, copy=True)
        Y = df.loc[:, list(TASKS)].to_numpy(dtype=np.float32, copy=True)
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]
    if np.isnan(Y_val).any():
        raise RuntimeError("Validation labels contain NaNs; regenerate data.")
    return Dataset(
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        feature_names=feature_names,
        task_names=TASKS,
    )


def binary_logloss(y_true, y_prob, eps=1e-12):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return float(-(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)).mean())


def binary_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    y_true = (y_true > 0.5).astype(np.int32, copy=False)
    n_pos = int(y_true.sum())
    n = int(y_true.size)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order].astype(np.float64, copy=False)
    sorted_y = y_true[order]

    ranks = np.empty(n, dtype=np.float64)
    i = 0
    r = 1.0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        span = j - i
        avg_rank = r + (span - 1) * 0.5
        ranks[i:j] = avg_rank
        r += span
        i = j

    sum_ranks_pos = float(ranks[sorted_y == 1].sum())
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
    return float(auc)


def mean_multitask_logloss(Y_true, Y_prob):
    Y_true = np.asarray(Y_true, dtype=np.float32)
    Y_prob = np.asarray(Y_prob, dtype=np.float32)
    if Y_true.shape != Y_prob.shape:
        raise ValueError(f"Shape mismatch: {Y_true.shape} vs {Y_prob.shape}")
    losses = [binary_logloss(Y_true[:, j], Y_prob[:, j]) for j in range(Y_true.shape[1])]
    return float(np.mean(losses))


def mean_multitask_auc(Y_true, Y_prob):
    Y_true = np.asarray(Y_true, dtype=np.float32)
    Y_prob = np.asarray(Y_prob, dtype=np.float32)
    if Y_true.shape != Y_prob.shape:
        raise ValueError(f"Shape mismatch: {Y_true.shape} vs {Y_prob.shape}")
    aucs = [binary_auc(Y_true[:, j], Y_prob[:, j]) for j in range(Y_true.shape[1])]
    return float(np.mean(aucs))


if __name__ == "__main__":
    ensure_data()
    ds = load_dataset()
    n_train = ds.X_train.shape[0]
    n_val = ds.X_val.shape[0]
    unlabeled = int(np.isnan(ds.Y_train).sum())
    total = int(np.prod(ds.Y_train.shape))
    frac = unlabeled / total if total else 0.0
    print(f"cache_dir={CACHE_DIR}")
    print(f"data_path={DATA_PATH}")
    print(f"tasks={','.join(ds.task_names)}")
    print(f"train_samples={n_train} val_samples={n_val} features={ds.X_train.shape[1]}")
    print(f"train_unlabeled_entries={unlabeled}/{total} ({frac:.1%})")
