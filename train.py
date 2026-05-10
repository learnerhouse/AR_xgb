import os
import time
import json

import numpy as np
import xgboost as xgb

from prepare import (
    TIME_BUDGET,
    CACHE_DIR,
    load_dataset,
    mean_multitask_logloss,
    binary_logloss,
    mean_multitask_auc,
    binary_auc,
)

BASE_XGB_PARAMS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "eval_metric": "logloss",
    "verbosity": 0,
}

MIN_PSEUDO_PER_TASK = 200
MAX_PSEUDO_PER_TASK = 50_000
MAX_SELF_TRAIN_ITERS = 50
TRIAL_PATIENCE_AUC = 10

SEARCH_SPACE = {
    "max_depth": [3, 4, 5, 6, 7, 8],
    "eta": [0.02, 0.03, 0.05, 0.08, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "min_child_weight": [1.0, 2.0, 5.0],
    "lambda": [0.0, 0.5, 1.0, 2.0],
    "alpha": [0.0, 0.1, 0.5],
    "tau": [0.8, 0.85, 0.9, 0.95],
    "pseudo_weight": [0.05, 0.1, 0.2, 0.3, 0.5],
    "num_boost_round": [150, 250, 400],
    "early_stopping_rounds": [15, 25, 40],
}


def _select_pseudo(prob, tau):
    prob = np.asarray(prob, dtype=np.float32)
    hi = prob >= tau
    lo = prob <= (1 - tau)
    chosen = hi | lo
    pseudo_y = (prob >= 0.5).astype(np.float32)
    return chosen, pseudo_y


t0_total = time.time()
time_budget = int(os.environ.get("AR_TIME_BUDGET", TIME_BUDGET))
seed = int(os.environ.get("AR_SEED", "42"))
rng = np.random.default_rng(seed)

ds = load_dataset()

X_train = ds.X_train
Y_train = ds.Y_train
X_val = ds.X_val
Y_val = ds.Y_val
task_names = ds.task_names

n_tasks = len(task_names)

t_start_training = time.time()

global_best_mean_auc = 0.0
global_best_mean_logloss = float("inf")
global_best_trial = -1
global_best_params = None
global_best_per_task_auc = [0.0] * n_tasks
global_best_per_task_logloss = [float("inf")] * n_tasks
effective_steps = []
trial_summaries = []


def _write_tsv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(fieldnames) + "\n")
        for row in rows:
            f.write("\t".join(str(row.get(k, "")) for k in fieldnames) + "\n")


def _sample_config():
    cfg = {
        "max_depth": int(rng.choice(SEARCH_SPACE["max_depth"])),
        "eta": float(rng.choice(SEARCH_SPACE["eta"])),
        "subsample": float(rng.choice(SEARCH_SPACE["subsample"])),
        "colsample_bytree": float(rng.choice(SEARCH_SPACE["colsample_bytree"])),
        "min_child_weight": float(rng.choice(SEARCH_SPACE["min_child_weight"])),
        "lambda": float(rng.choice(SEARCH_SPACE["lambda"])),
        "alpha": float(rng.choice(SEARCH_SPACE["alpha"])),
        "tau": float(rng.choice(SEARCH_SPACE["tau"])),
        "pseudo_weight": float(rng.choice(SEARCH_SPACE["pseudo_weight"])),
        "num_boost_round": int(rng.choice(SEARCH_SPACE["num_boost_round"])),
        "early_stopping_rounds": int(rng.choice(SEARCH_SPACE["early_stopping_rounds"])),
    }
    return cfg


trial = 0
while True:
    elapsed = time.time() - t_start_training
    remaining = time_budget - elapsed
    if remaining <= 0:
        break

    cfg = _sample_config()
    xgb_params = dict(BASE_XGB_PARAMS)
    xgb_params.update(
        {
            "max_depth": cfg["max_depth"],
            "eta": cfg["eta"],
            "subsample": cfg["subsample"],
            "colsample_bytree": cfg["colsample_bytree"],
            "min_child_weight": cfg["min_child_weight"],
            "lambda": cfg["lambda"],
            "alpha": cfg["alpha"],
        }
    )
    tau = cfg["tau"]
    pseudo_weight = cfg["pseudo_weight"]
    num_boost_round = cfg["num_boost_round"]
    early_stopping_rounds = cfg["early_stopping_rounds"]

    pseudo_labels = np.full_like(Y_train, np.nan, dtype=np.float32)
    pseudo_conf = np.zeros_like(Y_train, dtype=np.float32)

    best_mean_val = float("inf")
    best_per_task_logloss = [float("inf")] * n_tasks
    best_logloss_iter = -1

    best_mean_auc = 0.0
    best_per_task_auc = [0.0] * n_tasks
    best_auc_iter = -1
    no_improve_auc = 0

    iters = 0
    trial += 1

    while True:
        elapsed = time.time() - t_start_training
        remaining = time_budget - elapsed
        if remaining <= 0:
            break
        if iters >= MAX_SELF_TRAIN_ITERS:
            break

        iter_start = time.time()
        val_probs = np.zeros((X_val.shape[0], n_tasks), dtype=np.float32)
        train_pseudo_added = [0] * n_tasks

        for j in range(n_tasks):
            y_gold = Y_train[:, j]
            y_pseudo = pseudo_labels[:, j]
            gold_mask = ~np.isnan(y_gold)
            pseudo_mask = np.isnan(y_gold) & ~np.isnan(y_pseudo)
            y_combined = np.where(gold_mask, y_gold, y_pseudo).astype(np.float32)
            keep_mask = gold_mask | pseudo_mask

            if keep_mask.sum() == 0:
                raise RuntimeError(f"No training labels available for task {task_names[j]}")

            weights = np.zeros_like(y_combined, dtype=np.float32)
            weights[gold_mask] = 1.0
            weights[pseudo_mask] = pseudo_weight

            dtrain = xgb.DMatrix(X_train[keep_mask], label=y_combined[keep_mask], weight=weights[keep_mask])
            dval = xgb.DMatrix(X_val, label=Y_val[:, j])

            booster = xgb.train(
                xgb_params,
                dtrain,
                num_boost_round=num_boost_round,
                evals=[(dval, "val")],
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False,
            )

            val_probs[:, j] = booster.predict(dval).astype(np.float32)

            unlabeled_mask = np.isnan(y_gold)
            if unlabeled_mask.sum() == 0:
                continue

            dunlab = xgb.DMatrix(X_train[unlabeled_mask])
            prob_u = booster.predict(dunlab).astype(np.float32)
            chosen, pseudo_y = _select_pseudo(prob_u, tau)
            if chosen.sum() < MIN_PSEUDO_PER_TASK:
                continue

            chosen_local = np.flatnonzero(chosen)
            chosen_idx = np.flatnonzero(unlabeled_mask)[chosen_local]
            conf = np.maximum(prob_u[chosen_local], 1.0 - prob_u[chosen_local])
            chosen_pseudo = pseudo_y[chosen_local]
            order = np.argsort(-conf)
            chosen_idx = chosen_idx[order][:MAX_PSEUDO_PER_TASK]
            conf = conf[order][:MAX_PSEUDO_PER_TASK]
            chosen_pseudo = chosen_pseudo[order][:MAX_PSEUDO_PER_TASK]

            new_mask = np.isnan(pseudo_labels[chosen_idx, j]) | (conf > pseudo_conf[chosen_idx, j])
            final_idx = chosen_idx[new_mask]
            if final_idx.size > 0:
                pseudo_labels[final_idx, j] = chosen_pseudo[new_mask].astype(np.float32)
                pseudo_conf[final_idx, j] = conf[new_mask]
                train_pseudo_added[j] = int(final_idx.size)

        mean_val = mean_multitask_logloss(Y_val, val_probs)
        per_task_val = [binary_logloss(Y_val[:, j], val_probs[:, j]) for j in range(n_tasks)]
        mean_auc = mean_multitask_auc(Y_val, val_probs)
        per_task_auc = [binary_auc(Y_val[:, j], val_probs[:, j]) for j in range(n_tasks)]

        iters += 1
        dt = time.time() - iter_start

        if mean_val < best_mean_val:
            best_mean_val = mean_val
            best_per_task_logloss = per_task_val
            best_logloss_iter = iters

        if mean_auc > best_mean_auc:
            best_mean_auc = mean_auc
            best_per_task_auc = per_task_auc
            best_auc_iter = iters
            no_improve_auc = 0
        else:
            no_improve_auc += 1

        pseudo_total = int(np.sum(~np.isnan(pseudo_labels)))
        elapsed = time.time() - t_start_training
        remaining = time_budget - elapsed
        print(
            f"trial={trial:03d}  iter={iters:03d}  "
            f"mean_val_auc={mean_auc:.6f}  best_auc={best_mean_auc:.6f}  "
            f"mean_val_logloss={mean_val:.6f}  best_logloss={best_mean_val:.6f}  "
            f"no_improve_auc={no_improve_auc:02d}  dt={dt:.1f}s  remaining={remaining:.0f}s  "
            f"pseudo_total={pseudo_total}  pseudo_added={train_pseudo_added}"
        )

        if no_improve_auc >= TRIAL_PATIENCE_AUC:
            break

    if best_mean_auc > global_best_mean_auc:
        global_best_mean_auc = best_mean_auc
        global_best_mean_logloss = best_mean_val
        global_best_trial = trial
        global_best_params = {
            "xgb": xgb_params,
            "tau": tau,
            "pseudo_weight": pseudo_weight,
            "num_boost_round": num_boost_round,
            "early_stopping_rounds": early_stopping_rounds,
            "seed": seed,
        }
        global_best_per_task_auc = best_per_task_auc
        global_best_per_task_logloss = best_per_task_logloss

    print(
        f"trial_done={trial:03d}  best_auc={best_mean_auc:.6f}  best_logloss={best_mean_val:.6f}  "
        f"best_auc_iter={best_auc_iter}  best_logloss_iter={best_logloss_iter}  cfg={cfg}"
    )

    trial_summaries.append(
        {
            "trial": trial,
            "best_auc": f"{best_mean_auc:.6f}",
            "best_logloss": f"{best_mean_val:.6f}",
            "best_auc_iter": best_auc_iter,
            "best_logloss_iter": best_logloss_iter,
            "elapsed_s": f"{time.time() - t_start_training:.1f}",
            "cfg_json": json.dumps(cfg, ensure_ascii=False, separators=(",", ":")),
        }
    )

    if global_best_trial == trial:
        effective_steps.append(
            {
                "step": len(effective_steps) + 1,
                "trial": trial,
                "elapsed_s": f"{time.time() - t_start_training:.1f}",
                "global_best_auc": f"{global_best_mean_auc:.6f}",
                "global_best_logloss": f"{global_best_mean_logloss:.6f}",
                "trial_best_auc": f"{best_mean_auc:.6f}",
                "trial_best_logloss": f"{best_mean_val:.6f}",
                "best_auc_iter": best_auc_iter,
                "cfg_json": json.dumps(cfg, ensure_ascii=False, separators=(",", ":")),
                "xgb_params_json": json.dumps(xgb_params, ensure_ascii=False, separators=(",", ":")),
            }
        )


t1_total = time.time()

effective_tsv = os.path.join(CACHE_DIR, "effective_auc.tsv")
trials_tsv = os.path.join(CACHE_DIR, "trials.tsv")
_write_tsv(
    trials_tsv,
    trial_summaries,
    ["trial", "best_auc", "best_logloss", "best_auc_iter", "best_logloss_iter", "elapsed_s", "cfg_json"],
)
_write_tsv(
    effective_tsv,
    effective_steps,
    [
        "step",
        "trial",
        "elapsed_s",
        "global_best_auc",
        "global_best_logloss",
        "trial_best_auc",
        "trial_best_logloss",
        "best_auc_iter",
        "cfg_json",
        "xgb_params_json",
    ],
)

effective_png = os.path.join(CACHE_DIR, "effective_auc.png")
try:
    import matplotlib.pyplot as plt

    if effective_steps:
        xs = [int(r["step"]) for r in effective_steps]
        ys = [float(r["global_best_auc"]) for r in effective_steps]
        plt.figure(figsize=(10, 5))
        plt.plot(xs, ys, marker="o", linewidth=2)
        plt.xlabel("effective_step")
        plt.ylabel("global_best_auc")
        plt.title("Effective AUC Improvements")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(effective_png, dpi=150)
        plt.close()
except Exception:
    pass

print("---")
print(f"time_budget:            {time_budget}")
print(f"total_trials:           {trial}")
print(f"best_trial:             {global_best_trial}")
print(f"best_mean_val_auc:      {global_best_mean_auc:.6f}")
print(f"best_mean_val_logloss:  {global_best_mean_logloss:.6f}")
for name, v_auc, v_ll in zip(task_names, global_best_per_task_auc, global_best_per_task_logloss):
    print(f"best_{name}_auc:         {v_auc:.6f}")
    print(f"best_{name}_logloss:     {v_ll:.6f}")
print(f"training_seconds:       {time.time() - t_start_training:.1f}")
print(f"total_seconds:          {t1_total - t0_total:.1f}")
print(f"tasks:                  {','.join(task_names)}")
print(f"best_params:            {global_best_params}")
print(f"effective_auc_tsv:      {effective_tsv}")
print(f"trials_tsv:             {trials_tsv}")
print(f"effective_auc_png:      {effective_png}")
