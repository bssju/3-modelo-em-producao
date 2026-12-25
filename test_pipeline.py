"""Teste de integração local com dados sintéticos, sem dependência do Kaggle."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from model import create_pipeline, input_schema, predict_prices, validate_frame
from preprocessing import CATEGORICAS_AUSENCIA, NUMERICAS_AUSENCIA, ENCODINGS_ORDINAIS
import main

def fixture(n=120):
    rng = np.random.default_rng(42)
    cols = {}
    for c in sorted(set(NUMERICAS_AUSENCIA + [
        'LotFrontage', '1stFlrSF', '2ndFlrSF', 'FullBath', 'HalfBath', 'OpenPorchSF',
        'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'YrSold', 'YearBuilt', 'YearRemodAdd',
        'Fireplaces', 'PoolArea', 'OverallQual', 'GrLivArea', 'LotArea',
    ])):
        cols[c] = rng.integers(1, 100, n).astype(float)
    for c in sorted(set(CATEGORICAS_AUSENCIA + list(ENCODINGS_ORDINAIS) + ['Neighborhood'])):
        categories = list(ENCODINGS_ORDINAIS[c]) if c in ENCODINGS_ORDINAIS else ['A','B','C']
        cols[c] = rng.choice(categories, size=n).astype(object)
    cols['LotFrontage'][0] = np.nan
    cols['PoolQC'][0] = None
    return pd.DataFrame(cols)

class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = fixture()
        cls.schema = input_schema(cls.raw)
        cls.frame = validate_frame(cls.raw, cls.schema)
        y = np.log1p(50000 + 1500 * cls.frame['GrLivArea'])
        cls.pipeline = create_pipeline().fit(cls.frame, y)
        cls.metadata = {'model_name': 'synthetic', 'model_version': '1', 'run_id': 'test'}
        cls.bundle = {'pipeline': cls.pipeline, 'schema': cls.schema, 'metadata': cls.metadata}

    def test_prediction_and_unknown_category(self):
        frame = self.frame.head(2).copy()
        frame.loc[0, 'Neighborhood'] = 'unseen'
        frame.loc[0, 'LotFrontage'] = np.nan
        values = predict_prices(self.pipeline, frame)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0).all())

    def test_serialization_and_api(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / 'model.joblib'
            joblib.dump(self.bundle, file)
            with patch.object(main, 'MODEL_PATH', file), TestClient(main.app) as client:
                import json
                payload = json.loads(self.frame.head(1).to_json(orient='records'))[0]
                result = client.post('/predict', json={'features': payload})
                self.assertEqual(result.status_code, 200, result.text)
                self.assertAlmostEqual(result.json()['predicted_price_usd'], predict_prices(self.pipeline, self.frame.head(1))[0], places=2)
                self.assertEqual(result.json()['model_version'], '1')
                self.assertEqual(client.get('/health').status_code, 200)
                self.assertEqual(client.get('/schema').json(), self.schema)
                invalid = {**payload, 'GrLivArea': '1500'}
                self.assertEqual(client.post('/predict', json={'features': invalid}).status_code, 422)
                payload.pop('GrLivArea')
                self.assertEqual(client.post('/predict', json={'features': payload}).status_code, 422)

    def test_missing_model(self):
        with TemporaryDirectory() as folder:
            with patch.object(main, 'MODEL_PATH', Path(folder) / 'missing.joblib'), TestClient(main.app) as client:
                self.assertEqual(client.get('/health').status_code, 503)

if __name__ == '__main__':
    unittest.main()
