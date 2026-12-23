"""Check public training choices, shared folds and the Uni-Mol2 selection criterion."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train
from Transformers.train_unimol import GRID, rank_grid


class TrainingTests(unittest.TestCase):
    def test_published_settings(self):
        options = [(m, f) for m in train.ML for f in train.ML_FEATURES]
        options += [(m, f) for m in train.GNN for f in (*train.BASE_FEATURES, 'none')]
        options += [(m, None) for m in train.TRANSFORMERS]
        files = set()
        for model, feature in options:
            flags = ['--model', model] + (['--feature', feature] if feature else [])
            args = train.parse_args(flags)
            self.assertFalse(args.tune)
            self.assertTrue(json.loads(args.best_params.read_text()))
            files.add(args.best_params)
        self.assertEqual(len(files), 60)

    def test_model_feature_constraints(self):
        for flags in (['--model', 'chemberta', '--feature', 'maccs'],
                      ['--model', 'cmpnn', '--feature', 'interp_mordred'],
                      ['--model', 'xgboost'], ['--model', 'unimol2', '--n_trials', '1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train.parse_args(flags)

    def test_published_splits(self):
        for split in ('random', 'scaffold'):
            args = train.parse_args(['--model', 'unimol2', '--split', split])
            training, test, folds = train.load_split(args)
            self.assertEqual((len(training), len(test), len(folds)), (16211, 1800, 5))
            for i, (tr, va) in enumerate(folds):
                np.testing.assert_array_equal(va, np.flatnonzero(training.cv_fold == i))
                np.testing.assert_array_equal(tr, np.flatnonzero(training.cv_fold != i))

    def test_unimol_grid(self):
        self.assertEqual(len(GRID), 16)
        self.assertEqual(len({tuple(c.items()) for c in GRID.values()}), 16)
        for split, winner in [('random', 'cell06'), ('scaffold', 'cell10')]:
            args = train.parse_args(['--model', 'unimol2', '--split', split])
            self.assertEqual(json.loads(args.best_params.read_text()), GRID[winner])
            with (args.best_params.parent / 'unimol2_grid.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r['cell'] for r in rows}, set(GRID))
            for row in rows:
                for key, setting in GRID[row['cell']].items():
                    self.assertEqual(float(row[key]), setting)
                row['cv_mse_mean'] = float(row['cv_mse_mean'])
            ranked = rank_grid(rows)
            self.assertEqual(ranked[0]['cell'], winner)
            self.assertEqual(ranked, sorted(rows, key=lambda r: float(r['cv_rmse_mean'])))
        # These candidates intentionally have opposite MSE and RMSE rankings.
        records = [{'cell': 'cell01', 'cv_mse_mean': 0.26, 'cv_rmse_mean': 0.48},
                   {'cell': 'cell02', 'cv_mse_mean': 0.25, 'cv_rmse_mean': 0.50}]
        self.assertEqual(rank_grid(records)[0]['cell'], 'cell02')


if __name__ == '__main__':
    unittest.main()
