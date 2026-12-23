"""Small deterministic checks for CSV handling, formulae and evaluation."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict


class EvaluationTests(unittest.TestCase):
    def test_metrics_use_raw_log_predictions_and_strict_boundary(self):
        threshold = np.log10(30.)
        df = pd.DataFrame({'pred': [threshold, threshold + .1, threshold - .1, np.nan],
                           'value': [threshold + .1, threshold, threshold - .1, 0.],
                           'label': [0, 1, 0, 1]})
        result = predict.evaluate(df, 'example')
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['n_classification'], 3)
        self.assertAlmostEqual(result['RMSE'], np.sqrt(.02 / 3))
        self.assertAlmostEqual(result['MAE'], .2 / 3)
        self.assertAlmostEqual(result['R2'], 0.)
        for name in ['sensitivity', 'specificity', 'accuracy', 'MCC', 'ROC_AUC']:
            self.assertAlmostEqual(result[name], 1.)

    def test_invalid_label_and_unlabelled_input(self):
        frame = pd.DataFrame({'pred': [1., 2.]})
        self.assertEqual(predict.evaluate(frame, 'new'), {'dataset': 'new'})
        with self.assertRaisesRegex(ValueError, '0 or 1'):
            predict.evaluate(frame.assign(label=[1, 2]), 'bad')

    def test_duplicate_mapping_preserves_identifiers_and_invalid_rows(self):
        df = pd.DataFrame({'id': ['01', '02', '03', '04'], 'smiles': ['CCO', '', 'C', 'CCO']})
        args = SimpleNamespace(model='interp')
        with patch.object(predict, 'predict_unique', return_value=pd.DataFrame({'pred': [1., 2.]})) as fn:
            output = predict.predict(df, args)
        self.assertEqual(fn.call_args.args[0].smiles.tolist(), ['CCO', 'C'])
        self.assertEqual(output.id.tolist(), df.id.tolist())
        self.assertEqual(output.status.tolist(), ['ok', 'invalid_smiles', 'ok', 'ok'])
        np.testing.assert_allclose(output.pred, [1., np.nan, 2., 1.])

    def test_zero_similarity_and_identity(self):
        score = predict.compute_sdc(['C', 'N'], ['C'])
        np.testing.assert_allclose(score, [1., 0.])


if __name__ == '__main__':
    unittest.main()
