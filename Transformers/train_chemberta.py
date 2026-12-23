#!/usr/bin/env python
"""Fine-tune ChemBERTa-2 for HLM half-life regression (log10 t1/2, minutes).

Protocol mirrors CMPNN/train.py so the numbers are directly comparable:
  * folds        : use the training CSV's cv_fold assignments when present.
                   Otherwise use shuffled KFold (default 5 splits, seed 42).
  * target       : `value` column, used as given (log10 minutes). Standardised
                   with the fold-training mean/sd for optimisation only; all
                   reported metrics are in the original log10 units.
  * model select : validation MSE, early stopping with patience.
  * CV metrics   : mean +/- population sd (np.std, ddof=0) of the per-fold
                   validation metrics -- the same statistic CMPNN reports.
  * test         : mean of the 5 fold models' predictions; pred_std is the
                   population sd across the 5 fold models.

Outputs under --save_dir:
  fold_{k}/            best checkpoint for each fold (HF save_pretrained)
  best_params.json     selected hyperparameters
  search_results.json  completed Optuna trials and mean CV MSE
  test_results.csv     smiles,value,pred,pred_std
  final_metrics.json   per-fold train/val/test metrics + ensemble test metrics
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from optuna.samplers import TPESampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoConfig, AutoModelForSequenceClassification,
                          AutoTokenizer, get_linear_schedule_with_warmup)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv_folds import get_predefined_folds


# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_all_metrics(targets, preds):
    """Identical to CMPNN/train.py compute_all_metrics."""
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    if not np.isfinite(preds).all():
        return {'MSE': float('inf'), 'RMSE': float('inf'),
                'MAE': float('inf'), 'R2': float('-inf')}
    mse = float(mean_squared_error(targets, preds))
    return {'MSE': mse, 'RMSE': float(math.sqrt(mse)),
            'MAE': float(mean_absolute_error(targets, preds)),
            'R2': float(r2_score(targets, preds))}


def fmt(m):
    return (f"MSE={m['MSE']:.4f} RMSE={m['RMSE']:.4f} "
            f"MAE={m['MAE']:.4f} R2={m['R2']:.4f}")


class SmilesDataset(Dataset):
    def __init__(self, smiles, targets, tokenizer, max_length):
        self.enc = tokenizer(list(smiles), truncation=True, max_length=max_length,
                             padding=False)
        self.targets = np.asarray(targets, dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        item = {k: self.enc[k][i] for k in self.enc}
        item['labels'] = self.targets[i]
        return item


def make_collate(tokenizer):
    def collate(batch):
        labels = torch.tensor([b.pop('labels') for b in batch], dtype=torch.float32)
        out = tokenizer.pad(batch, return_tensors='pt')
        out['labels'] = labels
        return out
    return collate


# --------------------------------------------------------------------------- #
def build_model(ckpt, dropout):
    cfg = AutoConfig.from_pretrained(ckpt)
    cfg.num_labels = 1
    cfg.problem_type = 'regression'
    if dropout is not None:
        cfg.hidden_dropout_prob = dropout
        cfg.classifier_dropout = dropout
    return AutoModelForSequenceClassification.from_pretrained(ckpt, config=cfg)


@torch.no_grad()
def predict(model, loader, device, y_mean, y_std):
    model.eval()
    out = []
    for batch in loader:
        batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda' and torch.cuda.is_bf16_supported())):
            logits = model(**batch).logits
        out.append(logits.float().squeeze(-1).cpu().numpy())
    return np.concatenate(out) * y_std + y_mean


def train_one(model, train_loader, val_loader, val_y, device, lr, max_epochs,
              patience, y_mean, y_std, weight_decay, warmup_ratio, log=print):
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = len(train_loader) * max_epochs
    sched = get_linear_schedule_with_warmup(optim, int(warmup_ratio * total), total)
    loss_fn = nn.MSELoss()

    best_mse, best_state, best_epoch, since = float('inf'), None, -1, 0
    for epoch in range(max_epochs):
        model.train()
        run = 0.0
        for batch in train_loader:
            labels = batch.pop('labels').to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda' and torch.cuda.is_bf16_supported())):
                logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits.float(), (labels - y_mean) / y_std)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            run += loss.item() * labels.size(0)
        vm = compute_all_metrics(val_y, predict(model, val_loader, device, y_mean, y_std))
        log(f'    epoch {epoch:03d} train_loss={run / len(train_loader.dataset):.4f} val {fmt(vm)}')
        if vm['MSE'] < best_mse:
            best_mse, best_epoch, since = vm['MSE'], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                log(f'    early stop at epoch {epoch} (best {best_epoch})')
                break
    if best_state is None:
        raise ValueError('No finite validation MSE during training')
    model.load_state_dict(best_state)
    return best_mse, best_epoch


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--train', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--save_dir', required=True)
    p.add_argument('--checkpoint', default='DeepChem/ChemBERTa-77M-MLM')
    p.add_argument('--num_folds', type=int, default=5)
    p.add_argument('--split_seed', type=int, default=42)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_length', type=int, default=256)
    p.add_argument('--max_epochs', type=int, default=40)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--search_max_epochs', type=int, default=25)
    p.add_argument('--search_patience', type=int, default=4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup_ratio', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.1)
    # ---- Optuna (same mechanism as CMPNN/train.py) ----
    p.add_argument('--tune', action='store_true',
                   help='Run Optuna TPE search')
    p.add_argument('--n_trials', type=int, default=40,
                   help='Total number of Optuna trials, including pruned trials')
    p.add_argument('--optuna_storage', type=str, default=None,
                   help='e.g. sqlite:////abs/path/study.db - lets several workers share one study')
    p.add_argument('--optuna_study_name', type=str, default=None)
    p.add_argument('--tune_timeout_s', type=float, default=None,
                   help='per-process wall-clock cap for the search; unset = run all trials')
    p.add_argument('--tune_only', action='store_true',
                   help='stop after the search, do not fit the final ensemble')
    p.add_argument('--best_params_path', type=str, default=None,
                   help='JSON of hyperparameters; skips the search entirely')
    p.add_argument('--n_startup_trials', type=int, default=10,
                   help='trials before the median pruner starts acting')
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    logf = open(os.path.join(args.save_dir, 'train.log'), 'a')

    def log(*a):
        msg = ' '.join(str(x) for x in a)
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu')
    log(f'device={device} torch={torch.__version__} checkpoint={args.checkpoint}')
    log(f'args: {json.dumps(vars(args))}')

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)[['smiles', 'value']]
    log(f'train={len(train_df)} test={len(test_df)}')

    folds = get_predefined_folds(train_df, args.num_folds)
    if folds is None:
        folds = list(KFold(n_splits=args.num_folds, shuffle=True,
                           random_state=args.split_seed).split(train_df))
        log(f'CV: shuffled KFold, seed={args.split_seed}')
    else:
        log(f'CV: {len(folds)} predefined folds from cv_fold')

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    n_trunc = sum(1 for s in train_df['smiles']
                  if len(tokenizer(s)['input_ids']) > args.max_length)
    log(f'SMILES exceeding max_length={args.max_length}: {n_trunc}')

    collate = make_collate(tokenizer)
    test_ds = SmilesDataset(test_df['smiles'], test_df['value'], tokenizer, args.max_length)
    test_y = test_df['value'].to_numpy(dtype=np.float64)

    n_params = sum(p_.numel() for p_ in build_model(args.checkpoint, args.dropout).parameters())
    log(f'model parameters: {n_params:,}')

    # ---------------- hyperparameter search (mean CV val MSE) ---------------- #
    search_folds = folds

    def cv_score(cfg, tag, trial=None):
        """Mean validation MSE of one configuration over the scoring folds."""
        set_seed(args.seed)
        fold_mses = []
        for k, (tr, va) in enumerate(search_folds):
            tr_df, va_df = train_df.iloc[tr], train_df.iloc[va]
            y_mean = float(tr_df['value'].mean())
            y_std = float(tr_df['value'].std(ddof=0))
            tr_ds = SmilesDataset(tr_df['smiles'], tr_df['value'], tokenizer, args.max_length)
            va_ds = SmilesDataset(va_df['smiles'], va_df['value'], tokenizer, args.max_length)
            tr_ld = DataLoader(tr_ds, batch_size=cfg['batch_size'], shuffle=True,
                               collate_fn=collate, num_workers=0, drop_last=False)
            va_ld = DataLoader(va_ds, batch_size=256, shuffle=False, collate_fn=collate,
                               num_workers=0)
            model = build_model(args.checkpoint, cfg['dropout'])
            mse, ep = train_one(model, tr_ld, va_ld, va_df['value'].to_numpy(np.float64),
                                device, cfg['lr'], args.search_max_epochs, args.search_patience,
                                y_mean, y_std, cfg['weight_decay'], cfg['warmup_ratio'], log)
            fold_mses.append(mse)
            log(f'  [{tag}] fold {k} val MSE={mse:.4f} (epoch {ep})')
            del model
            torch.cuda.empty_cache()
            if trial is not None:
                # fold-level pruning: a configuration already far behind the
                # running median is abandoned without paying for the rest
                trial.report(float(np.mean(fold_mses)), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(fold_mses)), fold_mses

    def suggest(trial):
        """Search over all five trainable hyperparameters."""
        return {
            'lr': trial.suggest_float('lr', 1e-6, 1e-3, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
            'weight_decay': trial.suggest_float('weight_decay', 1e-4, 0.3, log=True),
            'warmup_ratio': trial.suggest_float('warmup_ratio', 0.0, 0.2),
            'dropout': trial.suggest_float('dropout', 0.0, 0.3),
        }

    fixed = {'weight_decay': args.weight_decay, 'warmup_ratio': args.warmup_ratio,
             'dropout': args.dropout}
    search = []
    if args.best_params_path:
        with open(args.best_params_path) as f:
            saved = json.load(f)
        best_cfg = {name: saved.get(name, default) for name, default in fixed.items()}
        best_cfg.update(lr=saved['lr'], batch_size=saved['batch_size'])
        log(f'loaded hyperparameters from {args.best_params_path}: {best_cfg}')
    elif args.tune:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            cfg = suggest(trial)
            tag = 'trial ' + str(trial.number)
            try:
                mean_mse, fold_mses = cv_score(cfg, tag, trial=trial)
            except optuna.TrialPruned:
                log(f'[optuna] {tag} pruned'); raise
            except (RuntimeError, ValueError) as e:
                log(f'[optuna] {tag} failed: {type(e).__name__}: {e}')
                return float('inf')
            log(f'[optuna] {tag} {cfg} -> mean CV val MSE={mean_mse:.4f}')
            search.append({**cfg, 'trial': trial.number,
                           'cv_val_mse': mean_mse, 'fold_val_mse': fold_mses})
            return mean_mse

        pruner = optuna.pruners.MedianPruner(n_startup_trials=args.n_startup_trials,
                                             n_warmup_steps=0)
        if args.optuna_storage:
            study = optuna.create_study(
                study_name=args.optuna_study_name or 'chemberta2',
                storage=args.optuna_storage, load_if_exists=True, direction='minimize',
                sampler=TPESampler(seed=args.seed), pruner=pruner)
            log(f'[optuna] shared storage {args.optuna_storage} '
                f'study={study.study_name} (worker seed={args.seed})')
        else:
            study = optuna.create_study(direction='minimize',
                                        sampler=TPESampler(seed=args.seed), pruner=pruner)
        log(f'[optuna] {len(search_folds)}-fold scoring, n_trials={args.n_trials} '
            f'(per worker), timeout={args.tune_timeout_s}')
        counted = sum(
            t.state == optuna.trial.TrialState.PRUNED or
            (t.state == optuna.trial.TrialState.COMPLETE and np.isfinite(t.value))
            for t in study.trials)
        if counted > args.n_trials:
            raise ValueError('Saved trial count exceeds --n_trials')
        if study.trials:
            study.sampler = TPESampler(seed=args.seed + len(study.trials))
        study.optimize(objective, n_trials=args.n_trials-counted, timeout=args.tune_timeout_s,
                       show_progress_bar=False)
        study.trials_dataframe().to_csv(os.path.join(args.save_dir, 'optuna_trials.csv'), index=False)
        if not np.isfinite(study.best_value):
            raise ValueError('No finite validation MSE during search')
        done = [t for t in study.trials if t.state.name == 'COMPLETE']
        log(f'[optuna] study holds {len(study.trials)} trial(s), {len(done)} complete')
        best_cfg = {**fixed, **study.best_params}
        log(f'[optuna] best trial #{study.best_trial.number} '
            f'mean CV val MSE={study.best_value:.4f}: {best_cfg}')
        with open(os.path.join(args.save_dir, 'study_summary.json'), 'w') as f:
            json.dump({'study': study.study_name,
                       'n_trials_requested': args.n_trials,
                       'n_trials_completed': len(done),
                       'n_scoring_folds': len(search_folds),
                       'search_max_epochs': args.search_max_epochs,
                       'search_patience': args.search_patience,
                       'best_value_mean_val_mse': study.best_value,
                       'best_trial': study.best_trial.number,
                       'best_params': study.best_params}, f, indent=2)
        with open(os.path.join(args.save_dir, 'search_results.json'), 'w') as f:
            json.dump({'mode': 'optuna', 'results': search,
                       'selected': study.best_params}, f, indent=2)
    else:
        p.error('Set --tune or --best_params_path')

    with open(os.path.join(args.save_dir, 'best_params.json'), 'w') as f:
        json.dump({**best_cfg, 'max_epochs': args.max_epochs, 'patience': args.patience,
                   'max_length': args.max_length,
                   'checkpoint': args.checkpoint, 'n_parameters': n_params}, f, indent=2)

    if args.tune_only:
        log('--tune_only: stopping after the search.')
        return

    # ---------------- final 5-fold ensemble ---------------- #
    lr, bs = best_cfg['lr'], best_cfg['batch_size']
    set_seed(args.seed)
    per_fold = {'train': [], 'val': [], 'test': []}
    test_preds = []
    oof = np.empty(len(train_df))
    test_ld = DataLoader(test_ds, batch_size=256, shuffle=False, collate_fn=collate, num_workers=0)

    for k, (tr, va) in enumerate(folds):
        log(f'===== Fold {k} =====')
        tr_df, va_df = train_df.iloc[tr], train_df.iloc[va]
        y_mean = float(tr_df['value'].mean())
        y_std = float(tr_df['value'].std(ddof=0))
        tr_ds = SmilesDataset(tr_df['smiles'], tr_df['value'], tokenizer, args.max_length)
        va_ds = SmilesDataset(va_df['smiles'], va_df['value'], tokenizer, args.max_length)
        tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, collate_fn=collate, num_workers=0)
        tr_eval_ld = DataLoader(tr_ds, batch_size=256, shuffle=False, collate_fn=collate, num_workers=0)
        va_ld = DataLoader(va_ds, batch_size=256, shuffle=False, collate_fn=collate, num_workers=0)

        model = build_model(args.checkpoint, best_cfg['dropout'])
        _, best_epoch = train_one(model, tr_ld, va_ld, va_df['value'].to_numpy(np.float64),
                                  device, lr, args.max_epochs, args.patience,
                                  y_mean, y_std, best_cfg['weight_decay'],
                                  best_cfg['warmup_ratio'], log)

        fold_dir = os.path.join(args.save_dir, f'fold_{k}')
        os.makedirs(fold_dir, exist_ok=True)
        model.save_pretrained(fold_dir)
        tokenizer.save_pretrained(fold_dir)
        with open(os.path.join(fold_dir, 'scaler.json'), 'w') as f:
            json.dump({'y_mean': y_mean, 'y_std': y_std, 'best_epoch': best_epoch}, f)

        m_tr = compute_all_metrics(tr_df['value'].to_numpy(np.float64),
                                   predict(model, tr_eval_ld, device, y_mean, y_std))
        oof[va] = predict(model, va_ld, device, y_mean, y_std)
        m_va = compute_all_metrics(va_df['value'].to_numpy(np.float64), oof[va])
        p_te = predict(model, test_ld, device, y_mean, y_std)
        m_te = compute_all_metrics(test_y, p_te)
        per_fold['train'].append(m_tr)
        per_fold['val'].append(m_va)
        per_fold['test'].append(m_te)
        test_preds.append(p_te)
        log(f'Fold {k} train {fmt(m_tr)}')
        log(f'Fold {k} val   {fmt(m_va)}')
        log(f'Fold {k} test  {fmt(m_te)}')
        del model
        torch.cuda.empty_cache()

    preds_matrix = np.stack(test_preds, axis=0)
    ens_pred = preds_matrix.mean(axis=0)
    ens_std = preds_matrix.std(axis=0)
    ens_metrics = compute_all_metrics(test_y, ens_pred)

    keys = ['MSE', 'RMSE', 'MAE', 'R2']

    def mean_std(ml):
        return {k_: [float(np.mean([m[k_] for m in ml])), float(np.std([m[k_] for m in ml]))]
                for k_ in keys}

    stats = {s: mean_std(per_fold[s]) for s in ('train', 'val', 'test')}
    out = test_df.copy()
    out['pred'] = ens_pred
    out['pred_std'] = ens_std
    for k, preds in enumerate(preds_matrix):
        out[f'pred_fold_{k}'] = preds
    train_df[['smiles', 'value']].assign(pred_oof=oof).to_csv(
        os.path.join(args.save_dir, 'oof_predictions.csv'), index=False)
    out.to_csv(os.path.join(args.save_dir, 'test_results.csv'), index=False)

    results = {
        'model': 'ChemBERTa-2',
        'checkpoint': args.checkpoint,
        'n_parameters': n_params,
        'selected_hparams': best_cfg,
        'ensemble_test': ens_metrics,
        'per_fold_train_mean_std': stats['train'],
        'per_fold_val_mean_std': stats['val'],
        'per_fold_test_mean_std': stats['test'],
        'per_fold_train_metrics': per_fold['train'],
        'per_fold_val_metrics': per_fold['val'],
        'per_fold_test_metrics': per_fold['test'],
        'runtime_seconds': time.time() - t0,
    }
    with open(os.path.join(args.save_dir, 'final_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    log('===== FINAL =====')
    for s in ('train', 'val', 'test'):
        ms = stats[s]
        log('  CV %-5s: %s' % (s, '  '.join(f'{k_} {ms[k_][0]:.4f} +/- {ms[k_][1]:.4f}' for k_ in keys)))
    log(f'  ENSEMBLE TEST: {fmt(ens_metrics)}')
    log(f'  runtime {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
