#!/usr/bin/env python
"""Train one PredHLM model family, using a fixed configuration or cross-validation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ML = ('xgboost', 'catboost', 'lightgbm', 'random_forest', 'svm', 'krr', 'knn', 'ann')
GNN = ('cmpnn', 'cmpnn_attn')
TRANSFORMERS = ('chemberta', 'unimol2')
BASE_FEATURES = ('rdkit2d', 'mordred', 'morgan', 'maccs')
ML_FEATURES = (*BASE_FEATURES, 'interp', 'interp_mordred')


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=ML + GNN + TRANSFORMERS)
    p.add_argument('--feature', choices=(*ML_FEATURES, 'none'),
                   help='Required for ML and CMPNN. Use none for a graph-only CMPNN.')
    p.add_argument('--split', choices=('random', 'scaffold'), default='random',
                   help='Choose packaged input files and the matching saved settings.')
    p.add_argument('--train', type=Path, help='Custom CSV with smiles, value and optional cv_fold')
    p.add_argument('--test', type=Path, help='Custom CSV with smiles and value')
    p.add_argument('--output_dir', type=Path, help='Output root (default results/<split>)')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--tune', action='store_true', help='Search by mean validation MSE')
    mode.add_argument('--best_params', type=Path, help='Load a hyperparameter JSON')
    p.add_argument('--n_trials', type=positive,
                   help='Optuna trial budget. Implies --tune. Uni-Mol2 always searches 16 settings.')
    p.add_argument('--resume_trials', action='store_true',
                   help='Resume from saved trials (automatic when tuning in the same directory)')
    p.add_argument('--n_folds', type=positive, default=5, help='CV fold count for custom data')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n_jobs', type=positive, default=4, help='Parallel workers for descriptors')
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto',
                   help='Device for CMPNN and transformers. ML models run on CPU.')
    p.add_argument('--dl_python', default=os.environ.get('PREDHLM_DL_PYTHON', sys.executable),
                   help='Python executable for CMPNN and transformers')
    p.add_argument('--epochs', type=positive, help='Override final training epochs in neural models')
    p.add_argument('--checkpoint', help='Optional local ChemBERTa directory or Uni-Mol2 base weights')
    a = p.parse_args(argv)

    if a.model in ML and a.feature not in ML_FEATURES:
        p.error('ML models require --feature ' + '/'.join(ML_FEATURES))
    if a.model in GNN and a.feature not in (*BASE_FEATURES, 'none'):
        p.error('CMPNN requires --feature none/' + '/'.join(BASE_FEATURES))
    if a.model in TRANSFORMERS and a.feature is not None:
        p.error('Omit --feature when training ChemBERTa or Uni-Mol2.')
    if a.checkpoint and a.model not in TRANSFORMERS:
        p.error('--checkpoint is only for transformers')
    if a.model in ML and (a.device == 'cuda' or a.epochs):
        p.error('ML models use CPU and their own iteration limits.')
    if a.n_folds < 2 or (a.model == 'unimol2' and a.n_folds != 5):
        p.error('Use at least two folds. Uni-Mol2 requires five folds.')
    if a.model == 'unimol2' and a.n_trials not in (None, 16):
        p.error('Uni-Mol2 uses the complete grid of 16 settings.')
    if (a.train is None) != (a.test is None):
        p.error('Provide both --train and --test to replace the packaged split.')
    if a.train is None:
        prefix = 'scaffold_' if a.split == 'scaffold' else ''
        a.train = ROOT / 'data' / ('scaffold_train.csv' if prefix else 'training.csv')
        a.test = ROOT / 'data' / (prefix + 'test.csv')
    if a.best_params and (a.n_trials or a.resume_trials):
        p.error('Choose a fixed configuration or a search budget.')
    feature = {'interp_mordred': 'mordred_interp', 'interp': 'rdkit2d_interp'}.get(a.feature, a.feature)
    a.name = {'chemberta': 'chemberta', 'unimol2': 'unimol2_84m'}.get(a.model, f'{a.model}_{feature}')
    preset = ROOT / 'configs' / 'best_params' / a.split / f'{a.name}.json'
    a.tune = bool(a.tune or a.n_trials or a.resume_trials or
                  (a.best_params is None and not preset.is_file()))
    if not a.tune:
        a.best_params = (a.best_params or preset).resolve()
        if not a.best_params.is_file():
            p.error(f'Missing parameter file {a.best_params}')
    a.n_trials = a.n_trials or (100 if a.model in ML else 16 if a.model == 'unimol2' else 40)
    a.output_dir = (a.output_dir or Path('results') / a.split).resolve()
    if (a.output_dir / 'model' / a.name).resolve().is_relative_to((ROOT / 'model').resolve()):
        p.error('Choose a training directory separate from the released weights.')
    return a


def load_split(a):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold
    from cv_folds import get_predefined_folds

    def read(path):
        frame = pd.read_csv(path)
        if frame.empty or not {'smiles', 'value'}.issubset(frame):
            raise ValueError(f'Expected a nonempty CSV with smiles and value in {path}')
        if frame.smiles.isna().any() or frame.smiles.str.strip().eq('').any():
            raise ValueError(f'Missing SMILES in {path}')
        frame['value'] = pd.to_numeric(frame.value)
        if not np.isfinite(frame.value).all():
            raise ValueError(f'Non-finite target in {path}')
        return frame

    train, test = read(a.train), read(a.test)
    if set(train.smiles) & set(test.smiles):
        raise ValueError('Training and test SMILES overlap.')
    if 'standard_inchikey' in train and 'standard_inchikey' in test:
        if set(train.standard_inchikey.dropna()) & set(test.standard_inchikey.dropna()):
            raise ValueError('Training and test Standard InChIKeys overlap.')
    if 'cv_fold' not in train:
        if a.split == 'scaffold':
            raise ValueError('Provide the predefined cv_fold column for a scaffold split.')
        train['cv_fold'] = -1
        for k, (_, va) in enumerate(KFold(a.n_folds, shuffle=True, random_state=a.seed).split(train)):
            train.loc[va, 'cv_fold'] = k
    folds = get_predefined_folds(train, a.n_folds)
    return train, test, folds


def run_neural(a, train, test, directory):
    executable = shutil.which(os.path.expanduser(a.dl_python))
    if not executable:
        raise SystemExit('Cannot find --dl_python. Set PREDHLM_DL_PYTHON to the DL interpreter.')
    # Pass validated folds to the second environment, including generated folds for custom data.
    training = directory / 'training.csv'
    train[['smiles', 'value', 'cv_fold']].to_csv(training, index=False)
    common = ['--train', str(training), '--test', str(a.test.resolve()),
              '--save_dir', str(directory), '--split_seed', str(a.seed),
              '--device', a.device]
    if a.model in GNN:
        script = ROOT / 'CMPNN' / 'train.py'
        if a.model == 'cmpnn_attn':
            common.append('--self_attention')
        if a.feature != 'none':
            from ml_train import cmpnn_table
            table = cmpnn_table(train, test, a.feature, directory, a.n_jobs)
            common.extend(['--global_features', a.feature, '--global_features_table', str(table)])
    else:
        script = ROOT / 'Transformers' / ('train_chemberta.py' if a.model == 'chemberta'
                                         else 'train_unimol.py')
        if a.checkpoint:
            path = Path(a.checkpoint).expanduser()
            common.extend(['--checkpoint', str(path.resolve()) if path.exists() else a.checkpoint])
    if a.epochs:
        flag = {'chemberta': '--max_epochs', 'unimol2': '--final_epochs'}.get(a.model, '--epochs')
        common.extend([flag, str(a.epochs)])
    if a.model == 'unimol2':
        common.extend(['--n_jobs', str(a.n_jobs)])
    else:
        common.extend(['--num_folds', str(a.n_folds), '--seed', str(a.seed)])

    command = [os.path.abspath(executable), '-u', str(script), *common]
    if a.tune and a.model != 'unimol2':
        # Fit the final ensemble in a fresh process so tuning cannot advance its RNG state.
        search = directory / 'search'
        tune = command.copy()
        tune[tune.index('--save_dir') + 1] = str(search)
        tune.extend(['--tune', '--tune_only', '--n_trials', str(a.n_trials),
                     '--optuna_storage', 'sqlite:///' + str(directory / 'optuna.sqlite'),
                     '--optuna_study_name', a.name + '_mse'])
        subprocess.run(tune, check=True, cwd=directory)
        a.best_params = (search / 'optuna' if a.model in GNN else search) / 'best_params.json'
    if a.best_params:
        command.extend(['--best_params_path', str(a.best_params)])
    subprocess.run(command, check=True, cwd=directory)


def main():
    a = parse_args()
    train, test, folds = load_split(a)
    directory = a.output_dir / 'model' / a.name
    directory.mkdir(parents=True, exist_ok=True)
    # Reusing a persisted search only makes sense for the very same inputs and folds.
    settings = dict(model=a.name, seed=a.seed, n_folds=a.n_folds, split=a.split,
                    checkpoint=a.checkpoint, objective='mean_validation_mse',
                    train_sha256=hashlib.sha256(a.train.read_bytes()).hexdigest(),
                    test_sha256=hashlib.sha256(a.test.read_bytes()).hexdigest())
    record = directory / 'training_config.json'
    if record.exists() and json.loads(record.read_text()) != settings:
        raise SystemExit('Inputs or settings have changed. Choose a new --output_dir.')
    record.write_text(json.dumps(settings, indent=2) + '\n')
    print(f'{a.name} ({a.split}), {len(train)} training and {len(test)} test rows', flush=True)
    print(f'Searching {a.n_trials} settings by mean validation MSE' if a.tune else
          f'Fixed settings from {a.best_params}', flush=True)
    print(f'Writing to {directory}', flush=True)
    if a.model in ML:
        from ml_train import fit
        fit(a, train, test, folds, directory)
    else:
        run_neural(a, train, test, directory)


if __name__ == '__main__':
    main()
