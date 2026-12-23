"""Fine-tune Uni-Mol2 84M for log10 HLM half-life using the published 16-point grid."""
import argparse
from itertools import product
import tempfile
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv_folds import get_predefined_folds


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


def mean_std(ml, keys=('MSE', 'RMSE', 'MAE', 'R2')):
    return {k: [float(np.mean([m[k] for m in ml])), float(np.std([m[k] for m in ml]))]
            for k in keys}


# --------------------------------------------------------------------------- #
def run_fit(train_csv, save_path, params, epochs, patience, args, folds):
    """Fit on five folds, then verify the actual indices and configuration."""
    from unimol_tools import MolTrain
    import torch
    import yaml

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    use_cuda = args.device != 'cpu' and torch.cuda.is_available()
    if any(len(tr) < params['batch_size'] for tr, _ in folds):
        raise ValueError('Each training fold needs at least one full mini-batch.')
    clf = MolTrain(task='regression', data_type='molecule',
                   epochs=epochs, learning_rate=params['lr'], batch_size=params['batch_size'],
                   early_stopping=patience, metrics='mse', max_norm=params['max_norm'],
                   split='select', split_group_col='cv_fold', kfold=5,
                   save_path=str(save_path), remove_hs=False,
                   smiles_col='smiles', target_cols=['value'],
                   target_normalize='auto', use_cuda=use_cuda, use_amp=use_cuda,
                   use_ddp=False, model_name='unimolv2', model_size='84m',
                   pretrained_model_path=args.checkpoint, conf_cache_level=0)
    # These parameters must reach DataHub and Trainer through the config.
    clf.config['split_seed'] = args.split_seed
    clf.config['seed'] = args.split_seed
    clf.config['warmup_ratio'] = params['warmup_ratio']
    if not use_cuda:
        clf.config['multi_process'] = False
    clf.fit(data=str(train_csv))
    actual = clf.data['split_nfolds']
    if len(actual) != len(folds) or any(
        not (np.array_equal(tr, a) and np.array_equal(va, b))
        for (tr, va), (a, b) in zip(actual, folds)
    ):
        raise RuntimeError('Uni-Mol2 train/validation indices differ from cv_fold')
    recorded = yaml.safe_load((save_path / 'config.yaml').read_text())
    expected = dict(learning_rate=params['lr'], batch_size=params['batch_size'],
                    warmup_ratio=params['warmup_ratio'], max_norm=params['max_norm'],
                    split_method='5fold_select', metrics='mse', split_seed=args.split_seed)
    for name, value in expected.items():
        if recorded.get(name) != value:
            raise RuntimeError(f'Unexpected Uni-Mol2 configuration for {name}')
    oof = np.asarray(clf.cv_pred, dtype=np.float64).reshape(-1)
    if len(oof) != sum(len(va) for _, va in folds) or not np.isfinite(oof).all():
        raise RuntimeError('Missing or invalid Uni-Mol2 validation predictions')
    return oof


def predict_per_fold(directory, test, args):
    """Use the same inference batches and padding as the released predictor."""
    import torch
    from predict_unimol import predict

    device = 'cuda' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu'
    columns = [c for c in ('smiles', 'unimol_batch', 'unimol_pad_atoms') if c in test]
    inputs = test[columns].astype(str)
    return predict(inputs, directory, device, args.n_jobs, mode='auto', return_folds=True)


GRID = {
    f'cell{i:02d}': dict(lr=lr, batch_size=8, warmup_ratio=warmup, max_norm=norm)
    for i, (warmup, norm, lr) in enumerate(product(
        (0.06, 0.1), (1.0, 2.5), (2e-5, 4e-5, 1e-4, 2e-4)), start=1)
}


def rank_grid(records):
    """Minimize mean per-fold MSE. RMSE remains a reporting metric."""
    return sorted(records, key=lambda r: (r['cv_mse_mean'], r['cell']))


def search(train_csv, y, folds, args):
    destination = args.save_dir / 'grid_results.csv'
    records = []
    if destination.exists():
        records = pd.read_csv(destination, float_precision='round_trip').to_dict('records')
        for row in records:
            if any(row[k] != v for k, v in GRID[row['cell']].items()):
                raise ValueError('Saved grid settings have changed')
            if not math.isfinite(row['cv_mse_mean']):
                raise ValueError('Saved grid contains a nonfinite validation MSE')
    completed = {row['cell'] for row in records}
    if len(completed) != len(records):
        raise ValueError('Duplicate grid cell')
    for cell, settings in GRID.items():
        if cell in completed:
            continue
        print('Searching', cell, settings, flush=True)
        # Keep the search checkpoint only while scoring its five validation folds.
        with tempfile.TemporaryDirectory(prefix=cell + '-', dir=args.save_dir) as work:
            oof = run_fit(train_csv, Path(work), settings, 12, 4, args, folds)
        scores = [compute_all_metrics(y[va], oof[va]) for _, va in folds]
        row = dict(cell=cell, **settings)
        for name, (avg, sd) in mean_std(scores).items():
            row[f'cv_{name.lower()}_mean'] = avg
            row[f'cv_{name.lower()}_sd'] = sd
        records.append(row)
        print(cell, 'mean validation MSE', row['cv_mse_mean'], flush=True)
        table = pd.DataFrame(rank_grid(records))
        table.index += 1
        tmp = destination.with_suffix('.tmp')
        table.to_csv(tmp, index_label='rank')
        tmp.replace(destination)

    best = rank_grid(records)[0]
    print('Selected', best['cell'], 'mean validation MSE', best['cv_mse_mean'])
    return GRID[best['cell']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--save_dir', type=Path, required=True)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--checkpoint', help='Local path to the Uni-Mol2 84M pretrained weights')
    p.add_argument('--split_seed', type=int, default=42)
    p.add_argument('--n_jobs', type=int, default=2)
    p.add_argument('--final_epochs', type=int, default=40)
    p.add_argument('--best_params_path', type=Path, help='Skip the grid and load a JSON')
    args = p.parse_args()
    dest = args.save_dir
    dest.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test, dtype={'unimol_batch': str})
    folds = get_predefined_folds(train, 5)
    if folds is None:
        folds = list(KFold(5, shuffle=True, random_state=args.split_seed).split(train))
        train['cv_fold'] = -1
        for k, (_, va) in enumerate(folds):
            train.loc[va, 'cv_fold'] = k
    train = train[['smiles', 'value', 'cv_fold']]
    train_csv = dest / 'unimol_train.csv'
    train.to_csv(train_csv, index=False)

    y = train.value.to_numpy(dtype=float)
    if args.best_params_path:
        saved = json.loads(args.best_params_path.read_text())
        params = {k: saved[k] for k in ('lr', 'batch_size', 'warmup_ratio', 'max_norm')}
    else:
        params = search(train_csv, y, folds, args)
    (dest / 'best_params.json').write_text(json.dumps(params, indent=2) + '\n')
    print('Final training', params, flush=True)
    oof = run_fit(train_csv, dest, params, args.final_epochs, 8, args, folds)
    train.assign(pred_oof=oof).to_csv(dest / 'oof_predictions.csv', index=False)
    val = [compute_all_metrics(y[va], oof[va]) for _, va in folds]
    matrix, flat = predict_per_fold(dest, test, args)
    test['unimol_2d_fallback'] = flat
    if matrix.shape != (5, len(test)) or not np.isfinite(matrix).all():
        raise RuntimeError('Unexpected test prediction matrix')
    test['pred'] = matrix.mean(axis=0)
    test['pred_std'] = matrix.std(axis=0)
    for k, values in enumerate(matrix):
        test[f'pred_fold_{k}'] = values
    test.to_csv(dest / 'test_results.csv', index=False)
    members = [compute_all_metrics(test.value, p) for p in matrix]
    result = dict(model='Uni-Mol2-84m', model_size='84m',
                  selected_hparams=dict(**params, epochs=args.final_epochs, early_stopping=8),
                  per_fold_val_metrics=val, per_fold_val_mean_std=mean_std(val),
                  per_fold_test_metrics=members, per_fold_test_mean_std=mean_std(members),
                  ensemble_test=compute_all_metrics(test.value, test.pred))
    (dest / 'final_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Test ensemble', fmt(result['ensemble_test']))


if __name__ == '__main__':
    main()
