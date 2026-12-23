"""Regression tests for per-molecule descriptor alignment and fold means."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import features


class FoldImputationTests(unittest.TestCase):
    def test_mordred_lag_six_is_independent_of_batch(self):
        normal = 'Brc1cccc2nc(C#Cc3ccccn3)ccc12'
        small = 'Nc1nccs1'
        lag_six = (
            'AATS6dv AATS6d AATS6s AATS6Z AATS6v AATS6se AATS6p AATS6i '
            'AATSC6dv AATSC6d AATSC6s AATSC6Z AATSC6v AATSC6se AATSC6p AATSC6i '
            'MATS6s MATS6Z MATS6se MATS6i '
            'GATS6dv GATS6d GATS6s GATS6Z GATS6v GATS6se GATS6p GATS6i'
        ).split()
        names = lag_six + ['nBr']

        def compute(smiles):
            X, columns = features.build_features(smiles, 'mordred', names_in=names, strict=True)
            self.assertEqual(columns, names)
            return X

        single = compute([normal])
        with self.assertWarns(UserWarning):
            small_only = compute([small])
        with self.assertWarns(UserWarning):
            batch = compute([normal, small])
        np.testing.assert_allclose(batch, np.vstack([single, small_only]), equal_nan=True)
        self.assertTrue(np.isfinite(batch[0]).all())
        self.assertAlmostEqual(batch[0, names.index('AATS6i')], 151.2899045, places=5)
        self.assertTrue(np.isnan(batch[1, :28]).all())
        np.testing.assert_array_equal(batch[:, -1], [1., 0.])

    def test_invalid_cells_preserve_valid_neighbors_and_saved_order(self):
        raw = pd.DataFrame({'a': [1., np.inf, 0.], 'b': ['error', 2., np.nan],
                            'c': [3., 4., -np.inf]})
        with patch.object(features, '_descriptor_frame', return_value=raw):
            with self.assertWarns(UserWarning):
                X, names = features.build_features(['C', 'N', 'O'], 'rdkit2d',
                                                    names_in=['b', 'c', 'a'], strict=True)
        self.assertEqual(names, ['b', 'c', 'a'])
        np.testing.assert_equal(X, [[np.nan, 3., 1.], [2., 4., np.nan], [np.nan, np.nan, 0.]])

    def test_strict_schema_rejects_unavailable_descriptor(self):
        with self.assertRaisesRegex(RuntimeError, 'UnknownDescriptor'):
            features.build_features(['C'], 'rdkit2d', names_in=['UnknownDescriptor'], strict=True)

    def test_each_fold_uses_its_own_mean_without_modifying_input(self):
        X = np.array([[np.nan, 0.], [4., np.inf], [-np.inf, 5.]])
        original = X.copy()
        for offset in (0., 10.):
            with self.subTest(offset=offset):
                scaler = StandardScaler().fit(np.array([[1., 4.], [3., 8.]]) + offset)
                expected = [[2. + offset, 0.], [4., 6. + offset], [2. + offset, 5.]]
                scaled = features.transform_fold(scaler, X)
                np.testing.assert_allclose(scaled, scaler.transform(expected))
                np.testing.assert_array_equal(scaled[~np.isfinite(X)], 0.)
                self.assertNotEqual(scaled[0, 1], 0.)
                np.testing.assert_equal(X, original)


if __name__ == '__main__':
    unittest.main()
