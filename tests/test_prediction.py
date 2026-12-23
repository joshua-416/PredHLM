"""Run the installed predictors on eight held-out structures and check archived values."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check(model, device, dl_python):
    expected = pd.read_csv(ROOT / f'data/example_predictions_{model}.csv')
    with TemporaryDirectory() as temp:
        out = Path(temp) / 'predictions.csv'
        cmd = [sys.executable, str(ROOT / 'predict.py'), '--model', model,
               '--input', str(ROOT / 'data/example.csv'), '--output', str(out),
               '--device', device]
        if dl_python:
            cmd.extend(['--dl_python', dl_python])
        subprocess.run(cmd, check=True, cwd=temp)
        actual = pd.read_csv(out)
    if actual.smiles.tolist() != expected.smiles.tolist():
        raise AssertionError('Input structures or row order changed')
    if not actual.status.eq('ok').all():
        raise AssertionError(f'Unexpected prediction status: {actual.status.tolist()}')
    for name in expected.columns.drop('smiles'):
        # The archived neural predictions were produced on GPUs. Check the
        # contributions individually so that compensating errors cannot pass.
        atol, rtol = 5e-5, 0.
        if name in ('pred_label', 'review_flag'):
            atol = 0.
        elif name == 'pred_half_life_min':
            atol, rtol = 0., 1.2e-4
        elif name in ('sdc', 'pred_xgboost', 'fold_std') or model == 'interp':
            atol = 1e-7
        np.testing.assert_allclose(actual[name].astype(float), expected[name], atol=atol,
                                   rtol=rtol, equal_nan=False, err_msg=f'{model} / {name}')
    np.testing.assert_allclose(actual.pred_half_life_min, 10**actual.pred, rtol=1e-9)
    if model == 'consensus':
        members = actual[['pred_xgboost', 'pred_cmpnn', 'pred_unimol2']]
        np.testing.assert_allclose(actual.pred, members.mean(axis=1), atol=1e-10)
        np.testing.assert_allclose(actual.ensemble_sd, members.std(axis=1, ddof=0), atol=1e-10)
    print(f'PASS {model}: {len(actual)} predictions, max absolute log10 error '
          f'{(actual.pred - expected.pred).abs().max():.3g}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=['interp', 'consensus', 'all'], default='all')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--dl_python')
    args = ap.parse_args()
    for name in (['interp', 'consensus'] if args.model == 'all' else [args.model]):
        check(name, args.device, args.dl_python)


if __name__ == '__main__':
    main()
