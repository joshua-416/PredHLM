"""ML regressors, descriptor alignment and shared CMPNN feature tables."""
import json
import os
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler

# Models
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import lightgbm as lgb
from catboost import CatBoostRegressor

# Preprocessing / metrics
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Cheminformatics
from rdkit import RDLogger

import features as F

RDLogger.logger().setLevel(RDLogger.CRITICAL)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
_N_ESTIMATORS_ES   = 2000   # fixed; early stopping sets the actual tree count
_EARLY_STOP_ROUNDS = 50
_N_THREADS         = 8
_ES_MODELS         = {'catboost', 'lightgbm', 'xgboost'}


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────
def choose_model(model_name: str, params: dict):
    """Instantiate a regressor by name with the given parameters."""
    params = deepcopy(params) or {}

    if model_name == 'lightgbm':
        params.setdefault('force_row_wise', True)
        params.setdefault('num_threads', _N_THREADS)
        params.setdefault('verbose', -1)
    elif model_name == 'catboost':
        params.setdefault('verbose', 0)
        params.setdefault('allow_writing_files', False)
        params.setdefault('thread_count', _N_THREADS)
    elif model_name == 'random_forest':
        params.setdefault('n_jobs', _N_THREADS)
    elif model_name == 'svm':
        # Cap iterations: libsvm SMO can stall for ill-conditioned (high C,
        # low gamma) combinations, making a single trial run for days.
        params.setdefault('max_iter', 100_000)

    factory = {
        'random_forest': RandomForestRegressor,
        'lightgbm':      LGBMRegressor,
        'xgboost':       XGBRegressor,
        'knn':           KNeighborsRegressor,
        'svm':           SVR,
        'krr':           KernelRidge,
        'catboost':      CatBoostRegressor,
        'ann':           MLPRegressor,
    }
    if model_name not in factory:
        raise ValueError(f'Unknown model: {model_name}')
    return factory[model_name](**params)


def _build_es_model(model_type: str, params: dict):
    """Build a CatBoost / LightGBM / XGBoost model configured for early stopping.

    n_estimators / iterations are fixed at _N_ESTIMATORS_ES; the actual number
    of trees is determined by early stopping at fit time.
    """
    params = deepcopy(params)

    if model_type == 'catboost':
        params.update({
            'iterations':            _N_ESTIMATORS_ES,
            'early_stopping_rounds': _EARLY_STOP_ROUNDS,
            'verbose':               0,
            'allow_writing_files':   False,
            'thread_count':          _N_THREADS,
        })
        return CatBoostRegressor(**params)

    if model_type == 'lightgbm':
        params.update({
            'n_estimators':   _N_ESTIMATORS_ES,
            'force_row_wise':  True,
            'num_threads':     _N_THREADS,
            'verbose':        -1,
        })
        return LGBMRegressor(**params)

    if model_type == 'xgboost':
        params.update({
            'n_estimators':          _N_ESTIMATORS_ES,
            'n_jobs':                _N_THREADS,
            'early_stopping_rounds': _EARLY_STOP_ROUNDS,
        })
        return XGBRegressor(**params)

    raise ValueError(f'Not an early-stopping model: {model_type}')


def _fit_es_model(model_type, model, tr_X, tr_y, va_X, va_y):
    """Fit an early-stopping model using each library's native API."""
    if model_type == 'catboost':
        model.fit(tr_X, tr_y, eval_set=(va_X, va_y), verbose=0)
    elif model_type == 'lightgbm':
        model.fit(tr_X, tr_y, eval_set=[(va_X, va_y)],
                  callbacks=[lgb.early_stopping(_EARLY_STOP_ROUNDS, verbose=False),
                             lgb.log_evaluation(-1)])
    elif model_type == 'xgboost':
        model.fit(tr_X, tr_y, eval_set=[(va_X, va_y)], verbose=False)


# ─────────────────────────────────────────────────────────────────────────────
# Scaling
# ─────────────────────────────────────────────────────────────────────────────
def fit_scaler(X_fit, skip_scaling: bool):
    """Fit a StandardScaler on X_fit.

    For binary fingerprints (skip_scaling=True) the scaler is neutralized
    (mean=0, scale=1) so transform() leaves the 0/1 values unchanged, while the
    saved scaler still applies to the full feature matrix.
    """
    sc = StandardScaler().fit(X_fit)
    if skip_scaling:
        sc.mean_[:]  = 0.0
        sc.scale_[:] = 1.0
        if getattr(sc, 'var_', None) is not None:
            sc.var_[:] = 1.0
    return sc


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameter search space
# ─────────────────────────────────────────────────────────────────────────────
def suggest_params(trial, model_type: str) -> dict:
    """Sample a hyperparameter set for an Optuna trial (regression)."""
    if model_type == 'catboost':
        return {
            'depth':             trial.suggest_int  ('depth',             3, 12),
            'learning_rate':     trial.suggest_float('learning_rate',     5e-3, 0.15, log=True),
            'l2_leaf_reg':       trial.suggest_float('l2_leaf_reg',       1.0, 50.0,  log=True),
            'min_child_samples': trial.suggest_int  ('min_child_samples', 10, 150),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.5, 1.0),
        }
    if model_type == 'lightgbm':
        return {
            'num_leaves':        trial.suggest_int  ('num_leaves',        15, 63),
            'max_depth':         trial.suggest_int  ('max_depth',         3, 12),
            'learning_rate':     trial.suggest_float('learning_rate',     5e-3, 0.2, log=True),
            'min_child_samples': trial.suggest_int  ('min_child_samples', 10, 150),
            'reg_alpha':         trial.suggest_float('reg_alpha',         1e-4, 10.0, log=True),
            'reg_lambda':        trial.suggest_float('reg_lambda',        1e-4, 10.0, log=True),
            'subsample':         trial.suggest_float('subsample',         0.5, 1.0),
            'colsample_bytree':  trial.suggest_float('colsample_bytree',  0.5, 1.0),
        }
    if model_type == 'xgboost':
        return {
            'max_depth':        trial.suggest_int  ('max_depth',        3, 12),
            'learning_rate':    trial.suggest_float('learning_rate',    5e-3, 0.2, log=True),
            'min_child_weight': trial.suggest_int  ('min_child_weight', 1, 50),
            'subsample':        trial.suggest_float('subsample',        0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha':        trial.suggest_float('reg_alpha',        1e-4, 10.0, log=True),
            'reg_lambda':       trial.suggest_float('reg_lambda',       1e-4, 10.0, log=True),
            'gamma':            trial.suggest_float('gamma',            0.0, 0.5),
        }
    if model_type == 'random_forest':
        return {
            'n_estimators':      trial.suggest_int        ('n_estimators',      200, 1500),
            'max_depth':         trial.suggest_int        ('max_depth',         5, 30),
            'min_samples_leaf':  trial.suggest_int        ('min_samples_leaf',  2, 30),
            'min_samples_split': trial.suggest_int        ('min_samples_split', 2, 30),
            'max_features':      trial.suggest_categorical('max_features', ['sqrt', 0.3, 0.5]),
        }
    if model_type == 'knn':
        return {
            'n_neighbors': trial.suggest_int        ('n_neighbors', 3, 25),
            'weights':     trial.suggest_categorical('weights', ['uniform', 'distance']),
            'metric':      trial.suggest_categorical('metric',  ['euclidean', 'manhattan']),
        }
    if model_type == 'svm':
        return {
            'C':       trial.suggest_float('C', 0.01, 100.0, log=True),
            'gamma':   trial.suggest_categorical('gamma', ['scale', 'auto']),
            'kernel':  trial.suggest_categorical('kernel', ['rbf', 'linear']),
            'epsilon': trial.suggest_float('epsilon', 0.01, 1.0, log=True),
        }
    if model_type == 'krr':
        kernel = trial.suggest_categorical('kernel', ['linear', 'rbf', 'polynomial'])
        params = {'alpha': trial.suggest_float('alpha', 0.01, 100.0, log=True),
                  'kernel': kernel}
        if kernel in ('rbf', 'polynomial'):
            params['gamma'] = trial.suggest_float('gamma', 1e-4, 1.0, log=True)
        return params
    if model_type == 'ann':
        n_layers   = trial.suggest_int('n_layers', 1, 3)
        layer_size = trial.suggest_int('layer_size', 64, 512)
        return {
            'hidden_layer_sizes':  tuple([layer_size] * n_layers),
            'activation':          trial.suggest_categorical('activation', ['relu', 'tanh']),
            'alpha':               trial.suggest_float('alpha', 1e-5, 0.1, log=True),
            'learning_rate_init':  trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
            'max_iter':            1000,
            'early_stopping':      True,
            'validation_fraction': 0.1,
            'n_iter_no_change':    20,
        }
    raise ValueError(f'Unknown model type: {model_type}')


# ─────────────────────────────────────────────────────────────────────────────
# K-fold training helpers
# ─────────────────────────────────────────────────────────────────────────────
def fit_one_fold(model_type, params, tr_X, tr_y, va_X, va_y,
                 *, skip_scaling, predict_X=None):
    """Fit one fold (own scaler) and return (val_mse, val_pred, predict_pred,
    model, scaler)."""
    scaler = fit_scaler(tr_X, skip_scaling)
    tr_Xs, va_Xs = F.transform_fold(scaler, tr_X), F.transform_fold(scaler, va_X)

    if model_type in _ES_MODELS:
        model = _build_es_model(model_type, params)
        _fit_es_model(model_type, model, tr_Xs, tr_y, va_Xs, va_y)
    else:
        model = choose_model(model_type, params)
        model.fit(tr_Xs, tr_y)

    va_pred = model.predict(va_Xs)
    val_mse = float(mean_squared_error(va_y, va_pred))
    pred_out = model.predict(F.transform_fold(scaler, predict_X)) if predict_X is not None else None
    return val_mse, va_pred, pred_out, model, scaler


def optimize_kfold(model_type, X, y, fold_splits, n_trials, skip_scaling, seed, study_path=None):
    """Optuna search; objective = mean validation MSE over the K folds."""
    def objective(trial):
        params = suggest_params(trial, model_type)
        scores = [fit_one_fold(model_type, params, X[tr], y[tr], X[va], y[va],
                               skip_scaling=skip_scaling)[0]
                  for tr, va in fold_splits]
        return float(np.mean(scores))

    options = {}
    if study_path is not None:
        options = dict(storage='sqlite:///' + os.path.abspath(study_path),
                       study_name='validation_mse', load_if_exists=True)
    study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=seed),
                                **options)
    remaining = n_trials
    if study_path is not None:
        signature = joblib.hash((model_type, X, y, fold_splits, skip_scaling, seed))
        recorded = study.user_attrs.get('input_signature')
        if recorded is None and not study.trials:
            study.set_user_attr('input_signature', signature)
        elif recorded != signature:
            raise ValueError(f'Model, training data or folds changed for {study_path}')
        completed = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
        if completed > n_trials:
            raise ValueError('Saved trial count exceeds --n_trials')
        remaining = n_trials - completed
        if study.trials:
            # Avoid replaying the initial random proposals on a fresh process.
            study.sampler = TPESampler(seed=seed + len(study.trials))
        print(f'  Optuna checkpoint: {completed} completed, {remaining} remaining', flush=True)
    if remaining:
        study.optimize(objective, n_trials=remaining, show_progress_bar=True)
    best = suggest_params(optuna.trial.FixedTrial(study.best_params), model_type)
    return best, study


def prepare_features(train, test, feature, model_dir, n_jobs):
    """Fit the descriptor schema on the training set and apply it to the test rows."""
    vocabulary = None
    if feature in F.INTERP_TYPES:
        vocabulary = F.build_efg_vocabulary(train.smiles, min_count=10)
        (model_dir / 'efg_vocabulary.json').write_text(json.dumps(vocabulary, indent=2))

    x, names = F.build_features(train.smiles, feature, efg_vocabulary=vocabulary,
                                n_jobs=n_jobs)
    if feature in F.DESCRIPTOR_TYPES:
        kept, report = F.reduce_descriptors(x, names)
        F.save_reduction(model_dir / f'{feature}_reduction.json', kept, report)
        x = x[:, [names.index(col) for col in kept]]
        names = kept
        pd.DataFrame({'Descriptor': names}).to_csv(
            model_dir / f'{feature}_names.csv', index=False)

    z, _ = F.build_features(test.smiles, feature, names_in=names,
                            efg_vocabulary=vocabulary, n_jobs=n_jobs, strict=True)
    print(f'Training {x.shape}, test {z.shape}', flush=True)
    return x, z, names


def cmpnn_table(train, test, feature, directory, n_jobs):
    """Compute the ML features in the ML environment before launching CMPNN."""
    x, z, names = prepare_features(train, test, feature, directory, n_jobs)
    values = np.vstack([x, z])
    if feature in F.FINGERPRINT_TYPES:
        start = 1 if feature == 'maccs' else 0
        names = [f'{feature}_{i + start}' for i in range(x.shape[1])]
        values = values.astype(np.int8)
    table = pd.DataFrame(values, columns=names)
    table.insert(0, 'smiles', pd.concat([train.smiles, test.smiles], ignore_index=True))
    dest = directory / 'global_features.csv.gz'
    table.drop_duplicates('smiles').to_csv(dest, index=False, compression={'method': 'gzip', 'compresslevel': 1})
    return dest


def regression(y, pred):
    mse = mean_squared_error(y, pred)
    return dict(mse=float(mse), rmse=float(np.sqrt(mse)), mae=float(mean_absolute_error(y, pred)),
                r2=float(r2_score(y, pred)))


def fit(args, train, test, folds, directory):
    x, z, _ = prepare_features(train, test, args.feature, directory, args.n_jobs)
    binary = args.feature in F.FINGERPRINT_TYPES
    y = train.value.to_numpy(dtype=float)
    yt = test.value.to_numpy(dtype=float)
    np.random.seed(args.seed)
    if args.tune:
        params, study = optimize_kfold(args.model, x, y, folds, args.n_trials, binary,
                                       args.seed, directory / 'optuna.sqlite')
        study.trials_dataframe().to_csv(directory / 'optuna_trials.csv', index=False)
        print(f'Best mean validation MSE {study.best_value:.8f}', flush=True)
    else:
        params = json.loads(args.best_params.read_text())

    (directory / 'best_params.json').write_text(json.dumps(params, indent=2) + '\n')
    # RF and ANN use NumPy's global random state. Reset it after tuning.
    np.random.seed(args.seed)
    oof = np.empty(len(y))
    predictions = []
    metrics = []
    for k, (tr, va) in enumerate(folds):
        print(f'Fitting fold {k + 1}/{len(folds)}', flush=True)
        _, p_val, p_test, model, scaler = fit_one_fold(
            args.model, params, x[tr], y[tr], x[va], y[va], skip_scaling=binary, predict_X=z)
        dest = directory / f'fold_{k}'
        dest.mkdir(exist_ok=True)
        joblib.dump(model, dest / 'model.pkl')
        joblib.dump(scaler, dest / 'scaler.pkl')
        oof[va] = p_val
        predictions.append(p_test)
        metrics.append(dict(dataset='validation', fold=k, **regression(y[va], p_val)))
        del model

    matrix = np.stack(predictions)
    avg = matrix.mean(axis=0)
    scores = regression(yt, avg)
    cv = pd.DataFrame(metrics)
    summary = cv[['mse', 'rmse', 'mae', 'r2']].mean().to_dict()
    metrics += [dict(dataset='Val_CV', **summary), dict(dataset='Test_Ensemble', **scores)]
    pd.DataFrame(metrics).to_csv(directory / 'cv_results.csv', index=False)
    train[['smiles', 'value', 'cv_fold']].assign(pred_oof=oof).to_csv(
        directory / 'oof_predictions.csv', index=False)
    out = test[['smiles', 'value']].assign(pred=avg, pred_std=matrix.std(axis=0))
    for k, p in enumerate(predictions):
        out[f'pred_fold_{k}'] = p
    out.to_csv(directory / 'test_results.csv', index=False)
    print('Mean validation metrics', summary)
    print('Test ensemble metrics', scores)
